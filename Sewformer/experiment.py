import os
from pathlib import Path
import requests
import time
import json
import shutil
import yaml

import torch
from torch import nn
try:
    from tracking import wb
except ImportError:  # when imported as part of a package context
    from .tracking import wb  # type: ignore

# My
import data
import models


def pick_device():
    """CUDA when available, otherwise CPU (never a hard-coded cuda index)."""
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def load_checkpoint_file(file, device=None):
    """Load a checkpoint saved by trainer.py / downloaded from HuggingFace.

    The official checkpoint contains tensors plus plain python scalars
    (epoch numbers, optimizer state), so ``weights_only=False`` is needed
    on torch>=2.6.  Only load checkpoints from sources you trust.
    """
    try:
        return torch.load(file, map_location=device or "cpu", weights_only=False)
    except TypeError:  # very old torch without the weights_only argument
        return torch.load(file, map_location=device or "cpu")


DEFAULT_CHECKPOINT_NAME = "Detr2d-V6-final-dif-ce-focal-schd-agp_checkpoint_37.pth"


def _system_json_checkpoint():
    """The ``checkpoint`` key of the local system.json, if set.

    This is the machine-local configuration file (like a .env): put the
    absolute or ``~/...`` path of your local checkpoint file there, e.g.
    ``"checkpoint": "~/ai-space/my-sewformer/hugging-asset/Detr2d-V6-final-dif-ce-focal-schd-agp_checkpoint_37.pth"``.
    """
    here = os.path.dirname(os.path.abspath(__file__))
    for cand in (os.path.join(os.getcwd(), "system.json"), os.path.join(here, "system.json")):
        if os.path.exists(cand):
            try:
                with open(cand) as f:
                    value = json.load(f).get("checkpoint")
                if value:
                    return os.path.expanduser(str(value))
            except Exception:
                return None
    return None


def checkpoint_candidates(config=None, explicit=None):
    """Checkpoint paths in resolution order (first existing file wins):

    1. explicit argument (e.g. ``--checkpoint`` CLI flag)
    2. ``$SEWFORMER_CHECKPOINT`` environment variable
    3. ``checkpoint`` key in the local ``system.json``
    4. ``NN.pre-trained`` / ``experiment.pre-trained`` in the yaml config
    5. default ``<Sewformer>/assets/ckpts/Detr2d-V6-..._checkpoint_37.pth``

    ``~`` is expanded in every candidate.
    """
    candidates = []

    def add(value):
        if value:
            expanded = os.path.expanduser(str(value))
            if expanded not in candidates:
                candidates.append(expanded)

    add(explicit)
    add(os.environ.get("SEWFORMER_CHECKPOINT"))
    add(_system_json_checkpoint())
    if isinstance(config, dict):
        exp_cfg = config.get("experiment") if isinstance(config.get("experiment"), dict) else {}
        nn_cfg = config.get("NN") if isinstance(config.get("NN"), dict) else {}
        add(exp_cfg.get("pre-trained"))
        add(nn_cfg.get("pre-trained"))
    here = os.path.dirname(os.path.abspath(__file__))
    add(os.path.join(here, "assets", "ckpts", DEFAULT_CHECKPOINT_NAME))
    return candidates


def strip_module_prefix(state_dict):
    """Checkpoints saved from DDP/DataParallel models carry a ``module.`` prefix."""
    if not isinstance(state_dict, dict):
        return state_dict
    out = {}
    for key, value in state_dict.items():
        new_key = key[len("module."):] if key.startswith("module.") else key
        out[new_key] = value
    return out

# ------- Class for experiment tracking and information storage -------
class ExperimentWrappper(object):
    """Class provides 
        * a convenient way to store & load experiment info with integration to wandb 
        * some functions & params shortcuts to access wandb functionality
        * for implemented functions, transparent workflow for finished and active (initialized) run 
        * for finished experiments, if w&b run info is specified, it has priority over the localy stored information

        Wrapper currently does NOT wrap one-liners routinely called for active runs like wb.log(), wb.watch()  
    """
    def __init__(self, config, wandb_username='', no_sync=False):
        """Init experiment tracking with wandb
            With no_sync==True, run won't sync with wandb cloud. 
            Note that resuming won't work for off-cloud runs as it requiers fetching files from the cloud"""

        self.checkpoint_filetag = 'checkpoint'
        self.final_filetag = 'fin_model_state'
        self.wandb_username = wandb_username
        
        self.project = config['experiment'].get('project_name', None)
        self.run_name = config['experiment'].get('run_name', None)
        self.run_id = config['experiment'].get('run_id', None)
        self.run_local_path = config['experiment'].get('local_dir', None)
        if not self.run_local_path:
            self.run_local_path = os.path.join('outputs', self.run_name or 'sewformer_run')
        if config['experiment'].get('is_training') and self.run_local_path is not None:
            os.makedirs(self.run_local_path, exist_ok=True)
        self._best_checkpoint_path = None
        self._last_checkpoint_path = None

        self.no_sync = no_sync

        self.in_config = config

        # cannot use wb.config, wb.run, etc. until run initialized & logging started & local path
        self.initialized = False  
        self.artifact = None
    
    # ----- start&stop ------
    def init_run(self, config={}):
        """Start wandb logging. 
            If run_id is known, run is automatically resumed.
            """
        if getattr(wb, '_is_local_stub', False):
            print('Experiment:Info: local (offline) tracking -- set SEWFORMER_USE_WANDB=1 to use wandb cloud')
        elif self.no_sync:
            os.environ['WANDB_MODE'] = 'dryrun'
            print('Experiment:Warning: run is not synced with wandb cloud')

        wb.init(
            name=self.run_name, project=self.project, config=config, 
            resume='allow', id=self.run_id,    # Resuming functionality
            dir=self.run_local_path,
            anonymous='allow')
        self.run_id = wb.run.id

        if not self.wandb_username and wb.run is not None:
            self.wandb_username = getattr(wb.run, 'entity', '') or ''
            if not getattr(wb, '_is_local_stub', False):
                print(f'{self.__class__.__name__}::WARNING::Running wandb in Anonymous Mode. Your temporary account is: {self.wandb_username}')

        self.initialized = True
        self.checkpoint_counter = 0
    
    def stop(self):
        """Stop wandb for current run. All logging finishes & files get uploaded"""
        if self.initialized:
            wb.finish()
        self.initialized = False

    # -------- run info ------
    def full_name(self):
        name = self.project if self.project else ''
        name += ('-' + self.run_name) if self.run_name else ''
        if self.run_id:
            name += ('-' + self.run_id)
        else:
            name += (self.in_config.get('NN', {}).get('pre-trained') or '') if isinstance(self.in_config.get('NN', {}), dict) else ''
        
        return name
    
    def last_epoch(self):
        """Id of the last epoch processed
            NOTE: part of resuming functionality, only for wandb runs
        """
        if self.initialized and wb.run is not None and 'epoch' in getattr(wb.run, 'summary', {}):
            return wb.run.summary['epoch']
        if not self.run_id:
            return -1
        run = self._run_object()
        return run.summary['epoch'] if 'epoch' in run.summary else -1
    
    def data_info(self):
        config = self._run_config()
        split_config = config['data_split']
        data_config = config['dataset']

        try:
            self.get_file('data_split.json', './wandb')
            split_config['filename'] = './wandb/data_split.json'
            # NOTE!!!! this is a sub-optimal workaround fix since the proper fix would require updates in class archtecture
            data_config['max_datapoints_per_type'] = None   # avoid slicing for correct loading of split on any machine
        except Exception as e:  # if file not found, training will just proceed with generated split

            print(f'{self.__class__.__name__}::Warning::Skipping loading split file from cloud..')
        
        try:
            self.get_file('panel_classes.json', './wandb')
            data_config['panel_classification'] = './wandb/panel_classes.json'
        except Exception as e:  # if file not found, training will just proceed with generated split
            print(f'{self.__class__.__name__}::Warning::Skipping loading panel classes file from cloud..')

        try:
            self.get_file('param_filter.json', './wandb')
            data_config['filter_by_params'] = './wandb/param_filter.json'
        except Exception as e:  # if file not found, training will just proceed with given setup
            print(f'{self.__class__.__name__}::Warning::Skipping loading parameter filter file from cloud..')

        # This part might be missing from the configs loaded from W&B runs
        if 'unseen_data_folders' not in data_config and 'dataset' in self.in_config and 'unseen_data_folders' in self.in_config['dataset']:
            data_config['unseen_data_folders'] = self.in_config['dataset']['unseen_data_folders']
        
        if not split_config:
            split_config = {'type': 'percent', 'split_on': 'folder', 'valid_per_type': 5,
                            'test_per_type': 10, 'random_seed': 0}
        batch_size = config.get('trainer', {}).get('batch_size') if isinstance(config.get('trainer'), dict) else config.get('batch_size')
        return split_config, batch_size, data_config
    
    def last_best_validation_loss(self):
        """Id of the last epoch processed
            NOTE: only for experiments running\loaded from wandb
        """
        if self.initialized and wb.run is not None:
            summary = getattr(wb.run, 'summary', {})
            return summary['best_valid_loss'] if 'best_valid_loss' in summary else None
        if not self.run_id:
            return None
        run = self._run_object()
        return run.summary['best_valid_loss'] if 'best_valid_loss' in run.summary else None

    def NN_config(self):
        """Run configuration params of NeuralNetwork model"""
        config = self._run_config()
        return config['NN']
    
    def add_statistic(self, tag, info, log=''):
        """Add info the run summary (e.g. stats on test set)"""
        
        # Log
        if log:
            print(f'{self.__class__.__name__}::Saving statistic <{log}>:')
            print(json.dumps(info, sort_keys=True, indent=2) if isinstance(info, dict) else info)

        if not self.run_id:
            print(f'{self.__class__.__name__}::Warning::Experiment not connected to the cloud. Statistic {tag} not synced')
            return 

        # different methods for on-going & finished runs
        if self.initialized:
            wb.run.summary[tag] = info
        else:
            if isinstance(info, dict):
                # NOTE Related wandb issue: https://github.com/wandb/client/issues/1934
                for key in info:
                    self.add_statistic(tag + '.' + key, info[key])
            else:
                run = self._run_object()
                run.summary[tag] = info
                run.summary.update()
    
    def add_config(self, tag, info):
        """Add new value to run config. Only for ongoing runs!"""
        if self.initialized:
            wb.config[tag] = info
        else:
            raise RuntimeError('ExperimentWrappper:Error:Cannot add config to finished run')

    def add_artifact(self, path, name, type):
        """Create a new wandb artifact and upload all the contents there"""
        if not self.run_id:
            print(f'{self.__class__.__name__}::Warning::Experiment not connected to the cloud. Artifact {name} not synced')
            return 

        path = Path(path)

        if not self.initialized:
            # can add artifacts only to existing runs!
            # https://github.com/wandb/client/issues/1491#issuecomment-726852201
            print('Experiment::Reactivating wandb run to upload an artifact {}!'.format(name))
            wb.init(id=self.run_id, project=self.project, resume='allow')

        artifact = wb.Artifact(name, type=type)
        if path.is_file():
            artifact.add_file(str(path))
        else:
            artifact.add_dir(str(path))
        wb.run.log_artifact(artifact)

        if not self.initialized:
            wb.finish()
    
    def is_finished(self):
        if not self.run_id:
            print(f'{self.__class__.__name__}::Warning::Requested status of run not connected to wandb')
            return True
        run = self._run_object()
        return run.state == 'finished'
    
    # ----- finished runs -- help with evaluation ----
    def load_dataset(self, data_root, eval_config={}, unseen=False, batch_size=5, load_all=False, sim_root=""):
        """Shortcut to load dataset
        
            NOTE: small default batch size for evaluation even on lightweights machines
        """
        split, _, data_config = self.data_info()
        if unseen:
            load_all = True  # load data as a whole without splitting
            data_config.update(data_folders=data_config['unseen_data_folders'])  # use the unseen folders list
        split = split if not load_all else None

        # Extra evaluation configuration
        data_config.update(eval_config)
        
        # Dataset -- GarmentDetrDataset(root_dir, sim_root, start_config, ...)
        data_class = getattr(data, data_config['class'])
        dataset = data_class(data_root, sim_root or data_root, data_config,
                             gt_caching=data_config.get('gt_caching', False),
                             feature_caching=data_config.get('feature_caching', False))
        if 'wrapper' in data_config and data_config["wrapper"] is not None:
            datawrapper_class = getattr(data, data_config["wrapper"])
            datawrapper = datawrapper_class(dataset, known_split=split, batch_size=batch_size)
        else:
            datawrapper = data.RealisticDatasetDetrWrapper(dataset, known_split=split, batch_size=batch_size)

        return dataset, datawrapper
    
    def load_detr_dataset(self, data_root, eval_config={}, unseen=False, batch_size=5, load_all=False, sim_root=""):
        """Shortcut to load dataset
        
            NOTE: small default batch size for evaluation even on lightweights machines
        """
        # data_config also contains the names of datasets to use
        split, _, data_config = self.data_info()  # note that run is not initialized -- we use info from finished run
        if unseen:
            load_all = True  # load data as a whole without splitting
            unseen_folders = data_config.get('unseen_data_folders')
            if unseen_folders:
                data_config.update(data_folders=unseen_folders)  # use the unseen folders list
        split = split if not load_all else None

        # Extra evaluation configuration
        data_config.update(eval_config)

        # Dataset -- GarmentDetrDataset(root_dir, sim_root, start_config, ...)
        data_class = getattr(data, data_config['class'])
        dataset = data_class(data_root, sim_root or data_root, data_config,
                             gt_caching=data_config.get('gt_caching', True),
                             feature_caching=data_config.get('feature_caching', False))

        datawrapper = data.RealisticDatasetDetrWrapper(dataset, known_split=split, batch_size=batch_size)
        if load_all:
            # evaluate on the whole dataset through the 'test' section
            from data.wrapper import collate_fn as _collate_fn
            datawrapper.loaders.test = torch.utils.data.DataLoader(
                dataset, batch_size=batch_size, shuffle=False, collate_fn=_collate_fn)
            datawrapper.loaders.validation = datawrapper.loaders.test
        return dataset, datawrapper
    
    def load_detr_model(self, data_config, others=False):
        model, criterion = models.build_former(self.in_config)
        device = pick_device()
        model = model.to(device)
        criterion = criterion.to(device)

        checkpoint = self.get_best_model(device=device)
        state_dict = checkpoint['model_state_dict'] if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint else checkpoint
        state_dict = strip_module_prefix(state_dict)
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if missing or unexpected:
            raise RuntimeError(
                'Checkpoint does not match the model built from the config '
                f'(missing={len(missing)}, unexpected={len(unexpected)}). '
                f'First missing: {list(missing)[:3]}, first unexpected: {list(unexpected)[:3]}. '
                'Check that configs/test.yaml matches the checkpoint '
                '(panel_classes_condenced.json -> 23 panel queries, num_edges=14).')
        model.eval()
        return model, criterion, device
    
    def recover_detr_model(self, data_config=None):
        if not data_config:
            data_config = self.data_info()[-1]
        model, criterion = models.build_former(yaml.safe_load(open(self.in_config["experiment"]["local_path"], "r")))
        device = pick_device()
        model = model.to(device)
        criterion.to(device)

        checkpoint = self.get_best_model(device=device)
        state_dict = checkpoint['model_state_dict'] if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint else checkpoint
        model.load_state_dict(strip_module_prefix(state_dict))
        model.eval()
        return model, criterion, device
    
    def prediction(self, save_to, model, datawrapper, criterion=None, nick='test', sections=['test'], art_name='multi-data', use_gt_stitches=False):
        """Perform inference and save predictions for a given model on a given dataset"""
        prediction_path = datawrapper.predict(model, save_to=save_to, sections=sections, orig_folder_names=True, use_gt_stitches=use_gt_stitches)

        if nick:
            self.add_statistic(nick + '_folder', os.path.basename(prediction_path), log='Prediction save path')

        if art_name:
            art_name = art_name if len(datawrapper.dataset.data_folders) > 1 else datawrapper.dataset.data_folders[0]
            self.add_artifact(prediction_path, art_name, 'result')

        return prediction_path
    
    def prediction_single(self, save_to, model, datawrapper, image, data_name="outside_single"):
        panel_order, panel_idx, prediction_img = datawrapper.predict_single(model, image, data_name, save_to)
        return panel_order, panel_idx, prediction_img
    
    def run_single_img(self, image, model, datawrapper):
        return datawrapper.run_single_img(image, model, datawrapper)
    


    # ---- file info -----
    def checkpoint_filename(self, check_id=None):
        """Produce filename for the checkpoint of given epoch"""
        check_id_str = '_{}'.format(check_id) if check_id is not None else ''
        return '{}{}.pth'.format(self.checkpoint_filetag, check_id_str)

    def artifactname(self, tag, with_version=True, version=None, custom_alias=None):
        """Produce name for wandb artifact for current run with fiven tag"""
        basename = (self.run_name or 'run') + '_' + str(self.run_id) + '_' + tag
        if custom_alias is not None:
            return basename + ':' + custom_alias

        # else -- return a name with versioning
        version_tag = ':v' + str(version) if version is not None else ':latest'
        return basename + version_tag if with_version else basename

    def final_filename(self):
        """Produce filename for the final model file (assuming PyTorch)"""
        return self.final_filetag + '.pth'

    def cloud_path(self):
        """Return virtual path to the current run on wandb could
            Implemented as a function to allow dynamic update of components with less bugs =)
        """
        if not self.run_id:
            raise RuntimeError('ExperimentWrappper:Error:Need to know run id to get path in wandb could')
        return self.wandb_username + '/' + self.project + '/' + self.run_id
    
    def local_wandb_path(self):
        if wb.run is not None and getattr(wb.run, 'dir', None):
            path = Path(wb.run.dir)
        else:
            path = Path(self.run_local_path or 'outputs') / 'wandb_local'
        path.mkdir(parents=True, exist_ok=True)
        return path

    def local_artifact_path(self):
        """create & maintain path to save files to-be-commited-as-artifacts"""
        path = self.local_wandb_path() / 'artifacts' / str(self.run_id)
        if not path.exists():
            path.mkdir(parents=True)
        return path

    # ----- working with files -------
    def get_checkpoint_file(self, to_path=None, version=None, device=None):
        """Load checkpoint file for given epoch from the cloud"""
        if not self.run_id:
            raise RuntimeError('ExperimentWrappper:Error:Need to know run id to restore specific checkpoint from the could')
        try:
            art_path = self._load_artifact(self.artifactname('checkpoint', version=version), to_path=to_path)
            for file in art_path.iterdir():  # only one file per checkpoint anyway
                return self._load_model_from_file(file, device)

        except Exception as e:  # raised when file is corrupted or not found
            print('ExperimentWrappper::Error::checkpoint from version \'{}\'is corrupted or lost: {}'.format(version if version else 'latest', e))
            raise e
    
    def get_best_model(self, to_path=None, device=None):
        """Load model parameters (model with best performance) from a local
            checkpoint file if one is configured/found, else from wandb.

        Local files win: ``NN.pre-trained`` / ``experiment.pre-trained`` in
        the config (the documented way to use the HuggingFace checkpoint),
        then the best checkpoint written by a local training run.
        """
        candidates = checkpoint_candidates(self.in_config)
        if self._best_checkpoint_path and self._best_checkpoint_path not in candidates:
            candidates.append(self._best_checkpoint_path)
        for cand in candidates:
            if cand and os.path.exists(cand):
                print(f'{self.__class__.__name__}::Info::Loading locally saved model from {cand}')
                return self._load_model_from_file(cand, device)
        if any(candidates):
            missing = [c for c in candidates if not os.path.exists(c)]
            raise FileNotFoundError(
                'ExperimentWrappper::Error::No checkpoint file found. Searched (in order): {}'.format(missing)
                + '\nPoint the code at your local checkpoint file in any of these configurable ways:\n'
                  '  1. --checkpoint PATH                     (CLI flag, highest priority)\n'
                  '  2. SEWFORMER_CHECKPOINT=PATH python ...  (environment variable)\n'
                  '  3. "checkpoint": "PATH" in Sewformer/system.json   (machine-local config, ~ is expanded), e.g.\n'
                  '     "checkpoint": "~/ai-space/my-sewformer/hugging-asset/Detr2d-V6-final-dif-ce-focal-schd-agp_checkpoint_37.pth"\n'
                  '  4. NN.pre-trained in the yaml config\n'
                  '  5. Sewformer/assets/ckpts/Detr2d-V6-final-dif-ce-focal-schd-agp_checkpoint_37.pth\n'
                  'Or download the official checkpoint from '
                  'https://huggingface.co/liulj/sewformer/resolve/main/Detr2d-V6-final-dif-ce-focal-schd-agp_checkpoint_37.pth')
        if self._last_checkpoint_path and os.path.exists(self._last_checkpoint_path):
            return self._load_model_from_file(self._last_checkpoint_path, device)
        if self.run_id:
            try:
                art_path = self._load_artifact(self.artifactname('checkpoint', custom_alias='best'), to_path=to_path)
                for file in art_path.iterdir():
                    print(file)
                    return load_checkpoint_file(file, device)
            except Exception as e:
                raise RuntimeError('ExperimentWrappper::Error::No file with best weights found in run {}'.format(self.cloud_path())) from e
        raise RuntimeError('ExperimentWrappper::Error:Need to know run_id to restore best model from the cloud OR path to the locally saved model ')

    def save_checkpoint(self, state, aliases=[], wait_for_upload=False):
        """Save given state dict as torch checkpoint.

            A local copy is always written under ``<local_dir>/checkpoints``
            (this is what makes fully-local training work); when a real
            wandb run is active the checkpoint is also logged as an artifact.
        """
        print('Experiment::Saving model state -- checkpoint (aliases={})'.format(aliases))
        filename = self.checkpoint_filename(self.checkpoint_counter)
        self.checkpoint_counter += 1

        ckpt_dir = Path(self.local_wandb_path()) / 'checkpoints'
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        local_path = ckpt_dir / filename
        torch.save(state, str(local_path))
        self._last_checkpoint_path = str(local_path)
        if 'best' in aliases:
            best_path = ckpt_dir / 'checkpoint_best.pth'
            try:
                shutil.copy2(str(local_path), str(best_path))
            except Exception:
                torch.save(state, str(best_path))
            self._best_checkpoint_path = str(best_path)

        if self.initialized and not getattr(wb, '_is_local_stub', False):
            artifact = wb.Artifact(self.artifactname('checkpoint', with_version=False), type='checkpoint')
            artifact.add_file(str(local_path))
            wb.run.log_artifact(artifact, aliases=['latest'] + list(aliases))
            if wait_for_upload:
                self._wait_for_upload(self.artifactname('checkpoint', version=self.checkpoint_counter - 1))
        return str(local_path)

    def get_file(self, filename, to_path='.'):
        """Download a file from the wandb experiment to given path or to currect directory"""
        if not self.run_id:
            raise RuntimeError('ExperimentWrappper:Error:Need to know run id to restore a file from the could')
        wb.restore(filename, run_path=self.project + '/' + self.run_id, replace=True, root=to_path)

    # ------- utils -------
    def _load_artifact(self, artifact_name, to_path=None):
        """Download a requested artifact withing current project. Return loaded path"""
        print('Experiment::Requesting artifacts: {}'.format(artifact_name))

        api = wb.Api({'project': self.project})
        artifact = api.artifact(name=artifact_name)
        filepath = artifact.download(str(to_path) if to_path else None)
        print('Experiment::Artifact saved to: {}'.format(filepath))

        return Path(filepath)

    def _run_object(self):
        """ Shortcut for getting reference to wandb api run object. 
            To uniformly access both ongoing & finished runs"""
        return wb.Api().run(self.cloud_path())
    
    def _run_config(self):
        """Shortcut for getting run configuration information"""
        if self.run_id and not getattr(wb, '_is_local_stub', False):
            run = wb.Api().run(self.cloud_path())
            return run.config
        else:
            return self.in_config
            
    def _wait_for_upload(self, artifact_name, max_attempts=10):
        """Wait for an upload of the given version of an artifact"""
        # follows the suggestion of https://github.com/wandb/client/issues/1486#issuecomment-726229978
        print('Experiment::Waiting for artifact {} upload'.format(artifact_name))
        attempt = 1
        while attempt <= max_attempts:
            try:
                time.sleep(5)
                self._load_artifact(artifact_name)
                print('Requested version is successfully syncronized')
                break
            except (ValueError, wb.CommError):
                attempt += 1
                print('Trying again')
        if attempt > max_attempts:
            print('Experiment::Warning::artifact {} is still not syncronized'.format(artifact_name))

    def _load_model_from_file(self, file, device=None):
        print(file)
        return load_checkpoint_file(file, device)
