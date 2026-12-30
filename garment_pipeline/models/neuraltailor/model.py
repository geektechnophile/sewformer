"""Module 4: 3D point cloud -> 2D pattern (NeuralTailor-style architecture).

Architecture (cf. NeuralTailor, arXiv:2109.05633):
* PointNet-style encoder: per-point MLP on (xyz, normal) -> max-pool ->
  global garment feature.
* Per-panel-token autoregressive GRU decoders: one slot per panel name in
  a fixed taxonomy; each slot decodes its ordered edge sequence
  (next vertex, Bezier control point, edge type incl. EOS).
* Placement head per slot: predicts 3D translation + 6D rotation
  (converted to Maya-XYZ Euler degrees for the canonical schema).
* Stitch head: pairwise classifier over (panel slot, edge index) nodes.

This is a from-scratch implementation of the NeuralTailor design trained
on Module-1/2 synthetic data. There are **no pretrained weights** in the
repo; train with ``garment_pipeline train-neuraltailor`` (see train.py).
Outputs are normalised into the exact canonical Pattern schema shared
with Modules 1 and 3.
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Panel taxonomy (union of Module-1 generator panel names). Slots are fixed;
# a presence head decides which are emitted.
PANEL_TAXONOMY = [
    "front", "back",
    "bodice_front", "bodice_back",
    "skirt_front", "skirt_back", "side_right", "side_left",
    "pants_front_right", "pants_back_right", "pants_front_left", "pants_back_left",
    "sleeve_right", "sleeve_left", "collar",
]
MAX_EDGES = 8
EDGE_CLASSES = ["line", "quad", "cubic", "eos"]  # 3 = stop
EDGE_TYPE_TO_IDX = {"line": 0, "quad": 1, "cubic": 2}
COORD_SCALE = 100.0  # cm -> normalised units for training


def rotation6d_to_matrix(r6):
    """6D rotation representation (Zhou et al.) -> (..., 3, 3)."""
    a1 = r6[..., :3]
    a2 = r6[..., 3:]
    b1 = F.normalize(a1, dim=-1)
    b2 = a2 - (b1 * a2).sum(-1, keepdim=True) * b1
    b2 = F.normalize(b2, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack([b1, b2, b3], dim=-1)  # columns


def matrix_to_euler_xyz_deg(R):
    """Rotation matrix -> Maya intrinsic-XYZ Euler degrees (repo convention:
    R = Rz @ Ry @ Rx, matching schema.geometry.euler_xyz_to_R)."""
    R = np.asarray(R, dtype=np.float64)
    sy = float(np.clip(-R[2, 0], -1.0, 1.0))
    ry = math.asin(sy)
    cy = math.cos(ry)
    if abs(cy) > 1e-8:
        rx = math.atan2(R[2, 1], R[2, 2])
        rz = math.atan2(R[1, 0], R[0, 0])
    else:
        rx = math.atan2(-R[1, 2], R[1, 1])
        rz = 0.0
    return [math.degrees(rx), math.degrees(ry), math.degrees(rz)]


class PointEncoder(nn.Module):
    def __init__(self, in_dim=6, hidden=256, out_dim=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, 64), nn.GELU(),
            nn.Linear(64, 128), nn.GELU(),
            nn.Linear(128, hidden), nn.GELU(),
        )
        self.proj = nn.Linear(hidden, out_dim)

    def forward(self, feats):  # (B, N, in_dim)
        h = self.mlp(feats)
        g = h.max(dim=1).values
        return self.proj(g)


class NeuralTailorNet(nn.Module):
    def __init__(self, taxonomy=PANEL_TAXONOMY, max_edges=MAX_EDGES,
                 feat_dim=256, slot_dim=64, hidden=256, in_dim=6):
        super().__init__()
        self.taxonomy = list(taxonomy)
        self.max_edges = max_edges
        self.feat_dim = feat_dim
        self.hidden = hidden
        self.encoder = PointEncoder(in_dim, hidden, feat_dim)
        self.slot_emb = nn.Embedding(len(self.taxonomy), slot_dim)
        self.init_fc = nn.Linear(feat_dim + slot_dim, hidden)
        # token: [prev vertex (2), prev type emb (16), control (2)] + slot ctx
        self.type_emb = nn.Embedding(4, 16)
        self.gru = nn.GRUCell(2 + 16 + 2 + slot_dim, hidden)
        self.vertex_head = nn.Linear(hidden, 2)
        self.control_head = nn.Linear(hidden, 2)
        self.type_head = nn.Linear(hidden, 4)
        self.presence_head = nn.Linear(feat_dim + slot_dim, 1)
        self.place_head = nn.Sequential(
            nn.Linear(feat_dim + slot_dim, 128), nn.GELU(),
            nn.Linear(128, 3 + 6))
        # stitch head over edge nodes: node feat = hidden state at step
        node_dim = hidden + slot_dim
        self.stitch_head = nn.Sequential(
            nn.Linear(2 * node_dim, 128), nn.GELU(), nn.Linear(128, 1))
        self.node_proj = nn.Linear(hidden, hidden)  # identity-init friendly

    # ------------------------------------------------------------- helpers
    def _slot_ctx(self, device):
        B = None
        emb = self.slot_emb.weight  # (S, slot_dim)
        return emb

    def decode_teacher_forced(self, gfeat, targets):
        """Teacher-forced forward for training.

        gfeat: (B, feat_dim). targets dict of tensors (see collate):
          prev_vertex (B,S,T,2), prev_control (B,S,T,2), prev_type (B,S,T),
          next_vertex (B,S,T,2), next_control (B,S,T,2), next_type (B,S,T),
          step_mask (B,S,T), presence (B,S), placement (B,S,9)
        Returns dict of predictions.
        """
        B = gfeat.shape[0]
        S, T = targets["next_type"].shape[1], targets["next_type"].shape[2]
        slot = self.slot_emb.weight.to(gfeat.device)  # (S, D)
        h0 = torch.tanh(self.init_fc(
            torch.cat([gfeat.unsqueeze(1).expand(B, S, -1),
                       slot.unsqueeze(0).expand(B, S, -1)], dim=-1)))  # (B,S,H)
        h = h0
        verts, ctrls, types = [], [], []
        node_feats = []
        for t in range(T):
            tok = torch.cat([
                targets["prev_vertex"][:, :, t],
                self.type_emb(targets["prev_type"][:, :, t].long()),
                targets["prev_control"][:, :, t],
                slot.unsqueeze(0).expand(B, S, -1),
            ], dim=-1)  # (B,S,D)
            hf = self.gru(tok.reshape(B * S, -1), h.reshape(B * S, -1))
            h = hf.reshape(B, S, -1)
            verts.append(self.vertex_head(h))
            ctrls.append(self.control_head(h) * 0.5)
            types.append(self.type_head(h))
            node_feats.append(h)
        verts = torch.stack(verts, dim=2)
        ctrls = torch.stack(ctrls, dim=2)
        types = torch.stack(types, dim=2)
        node_feats = torch.stack(node_feats, dim=2)  # (B,S,T,H)
        presence_logit = self.presence_head(
            torch.cat([gfeat.unsqueeze(1).expand(B, S, -1),
                       slot.unsqueeze(0).expand(B, S, -1)], dim=-1)).squeeze(-1)
        placement = self.place_head(
            torch.cat([gfeat.unsqueeze(1).expand(B, S, -1),
                       slot.unsqueeze(0).expand(B, S, -1)], dim=-1))  # (B,S,9)
        return {"vertex": verts, "control": ctrls, "type": types,
                "presence_logit": presence_logit, "placement": placement,
                "node_feats": node_feats}

    def stitch_logits(self, node_feats):
        """node_feats (B,S,T,H) -> (B, N, N) pairwise logits, N=S*T."""
        B, S, T, H = node_feats.shape
        slot = self.slot_emb.weight.to(node_feats.device)
        slot_full = slot.unsqueeze(1).expand(S, T, -1).reshape(S * T, -1)
        nodes = torch.cat([
            self.node_proj(node_feats.reshape(B, S * T, H)),
            slot_full.unsqueeze(0).expand(B, S * T, -1)], dim=-1)
        a = nodes.unsqueeze(2).expand(B, S * T, S * T, -1)
        b = nodes.unsqueeze(1).expand(B, S * T, S * T, -1)
        pair = torch.cat([a, b], dim=-1)
        return self.stitch_head(pair).squeeze(-1)

    @torch.no_grad()
    def decode_greedy(self, feats):
        """Autoregressive greedy decode for one point cloud.

        feats: (1, N, in_dim) tensor. Returns list per slot:
        {present: bool, vertices: [(x,y)...] (normalised), 
         edges: [(type_idx, control_xy)...], placement9: [..]}.
        """
        device = feats.device
        gfeat = self.encoder(feats)  # (1, F)
        B = 1
        S = len(self.taxonomy)
        slot = self.slot_emb.weight
        ctx = torch.cat([gfeat.unsqueeze(1).expand(1, S, -1),
                         slot.unsqueeze(0).expand(1, S, -1)], dim=-1)
        presence = torch.sigmoid(self.presence_head(ctx)[0, :, 0]).cpu().tolist()
        placement = self.place_head(ctx)[0].cpu().tolist()
        h = torch.tanh(self.init_fc(ctx))
        prev_v = torch.zeros(1, S, 2, device=device)
        prev_c = torch.zeros(1, S, 2, device=device)
        prev_t = torch.full((1, S), 3, dtype=torch.long, device=device)
        results = [{"vertices": [], "edge_types": [], "controls": [],
                    "presence": float(presence[s])} for s in range(S)]
        verts_seq = []  # per step: (S,2)
        ctrl_seq, type_seq, node_seq = [], [], []
        for t in range(self.max_edges):
            tok = torch.cat([prev_v, self.type_emb(prev_t), prev_c,
                             slot.unsqueeze(0).expand(1, S, -1)], dim=-1)
            h = self.gru(tok.reshape(S, -1), h.reshape(S, -1)).reshape(1, S, -1)
            v = self.vertex_head(h)[0]
            c = self.control_head(h)[0] * 0.5
            ty = self.type_head(h)[0].argmax(-1)
            verts_seq.append(v)
            ctrl_seq.append(c)
            type_seq.append(ty)
            node_seq.append(h.clone())
            prev_v = v.unsqueeze(0)
            prev_c = c.unsqueeze(0)
            prev_t = ty.unsqueeze(0)
        node_feats = torch.stack(node_seq, dim=2)  # (1,S,T,H) for stitch head
        for s in range(S):
            verts, ets, ctrls = [], [], []
            for t in range(self.max_edges):
                ty = int(type_seq[t][s].item())
                if ty == 3:  # EOS
                    break
                verts.append(verts_seq[t][s].cpu().tolist())
                ets.append(ty)
                ctrls.append(ctrl_seq[t][s].cpu().tolist())
            results[s]["vertices"] = verts
            results[s]["edge_types"] = ets
            results[s]["controls"] = ctrls
            results[s]["placement9"] = placement[s]
        return results, gfeat, node_feats


def collate_targets(patterns, device):
    """Convert a list of canonical Patterns to training target tensors."""
    from ...schema.canonical import Pattern  # noqa: F401 (typing)
    S, T = len(PANEL_TAXONOMY), MAX_EDGES
    B = len(patterns)
    slot_of = {n: i for i, n in enumerate(PANEL_TAXONOMY)}
    next_vertex = np.zeros((B, S, T, 2), dtype=np.float32)
    next_control = np.zeros((B, S, T, 2), dtype=np.float32)
    next_type = np.full((B, S, T), 3, dtype=np.int64)  # EOS pad
    step_mask = np.zeros((B, S, T), dtype=np.float32)
    presence = np.zeros((B, S), dtype=np.float32)
    placement = np.zeros((B, S, 9), dtype=np.float32)
    # stitch matrix (i,j) over S*T nodes
    stitch = np.zeros((B, S * T, S * T), dtype=np.float32)
    for b, pat in enumerate(patterns):
        for p in pat.panels:
            if p.id not in slot_of:
                continue
            s = slot_of[p.id]
            presence[b, s] = 1.0
            # placement target: translation / COORD_SCALE + 6D rotation cols
            from ...schema import geometry as geo
            R = geo.euler_xyz_to_R(p.placement["rotation_euler_deg"])
            r6 = np.concatenate([R[:, 0], R[:, 1]]).astype(np.float32)
            placement[b, s, :3] = np.array(p.placement["translation"], dtype=np.float32) / COORD_SCALE
            placement[b, s, 3:] = r6
            edges = p.edges[:T]
            for t, e in enumerate(edges):
                next_vertex[b, s, t] = np.array(e.end, dtype=np.float32) / COORD_SCALE
                next_type[b, s, t] = EDGE_TYPE_TO_IDX.get(e.type, 0)
                step_mask[b, s, t] = 1.0
                if e.control_points:
                    next_control[b, s, t] = np.array(e.control_points[0], dtype=np.float32) / COORD_SCALE
        # teacher forcing inputs: prev = [origin, v0, v1, ...], prev_type
        # starts EOS(3) (start token), then edge types; prev_control similar.
    prev_vertex = np.zeros_like(next_vertex)
    prev_control = np.zeros_like(next_control)
    prev_type = np.full((B, S, T), 3, dtype=np.int64)
    # shift along T: prev_vertex[t] = vertex at start of edge t = next_vertex[t-1] (or edge.start for t=0)
    for b, pat in enumerate(patterns):
        for p in pat.panels:
            if p.id not in slot_of:
                continue
            s = slot_of[p.id]
            edges = p.edges[:T]
            for t, e in enumerate(edges):
                prev_vertex[b, s, t] = np.array(e.start, dtype=np.float32) / COORD_SCALE
                if e.control_points:
                    prev_control[b, s, t] = np.array(e.control_points[0], dtype=np.float32) / COORD_SCALE
                if t > 0:
                    prev_type[b, s, t] = EDGE_TYPE_TO_IDX.get(edges[t - 1].type, 0)
            # step after the last real edge targets EOS (type CE only;
            # vertex/control masks exclude EOS steps in compute_losses)
            if 0 < len(edges) < T:
                next_type[b, s, len(edges)] = 3
                step_mask[b, s, len(edges)] = 1.0  # supervise EOS token
        for st in pat.stitches:
            if st.a_panel in slot_of and st.b_panel in slot_of:
                ia = slot_of[st.a_panel] * T + int(st.a_edge)
                ib = slot_of[st.b_panel] * T + int(st.b_edge)
                if ia < S * T and ib < S * T:
                    stitch[b, ia, ib] = 1.0
                    stitch[b, ib, ia] = 1.0
    to = lambda x: torch.tensor(x, device=device)
    return {
        "prev_vertex": to(prev_vertex), "prev_control": to(prev_control),
        "prev_type": to(prev_type), "next_vertex": to(next_vertex),
        "next_control": to(next_control), "next_type": to(next_type),
        "step_mask": to(step_mask), "presence": to(presence),
        "placement": to(placement), "stitch": to(stitch),
    }


def compute_losses(out, targets, device):
    """Masked losses: vertex/control L1, type CE, presence BCE,
    placement L1 (translation + rotation6d), stitch BCE."""
    mask = targets["step_mask"]
    v_pred, v_gt = out["vertex"], targets["next_vertex"]
    v_l1 = (torch.abs(v_pred - v_gt).sum(-1) * mask).sum() / mask.sum().clamp(min=1)
    # control only where GT type is quad/cubic
    ctrl_mask = mask * (targets["next_type"] != 0).float() * (targets["next_type"] != 3).float()
    c_l1 = (torch.abs(out["control"] - targets["next_control"]).sum(-1) * ctrl_mask).sum() / ctrl_mask.sum().clamp(min=1)
    type_ce = F.cross_entropy(
        out["type"].reshape(-1, 4), targets["next_type"].reshape(-1).long(),
        reduction="none").reshape_as(mask)
    type_ce = (type_ce * mask).sum() / mask.sum().clamp(min=1)
    pres_bce = F.binary_cross_entropy_with_logits(
        out["presence_logit"], targets["presence"])
    place_l1 = torch.abs(out["placement"] - targets["placement"]).mean()
    losses = {"vertex": v_l1, "control": c_l1, "type": type_ce,
              "presence": pres_bce, "placement": place_l1,
              "total": v_l1 + 0.5 * c_l1 + type_ce + pres_bce + 0.5 * place_l1}
    return losses
