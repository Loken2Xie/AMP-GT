# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
import torch.nn.functional as F


class RBFEncoding(nn.Module):
    """Radial Basis Function encoding for pairwise distances."""

    def __init__(self, num_centers=16, d_min=0.0, d_max=20.0, sigma_scale=1.0):
        super().__init__()
        centers = torch.linspace(d_min, d_max, num_centers)
        self.register_buffer("centers", centers)
        sigma = (d_max - d_min) / max(num_centers - 1, 1) * sigma_scale
        # buffer so it follows .to(device)
        self.register_buffer("sigma", torch.tensor(float(sigma)))

    def forward(self, d):
        # d: (...,) -> (..., num_centers)
        return torch.exp(-((d.unsqueeze(-1) - self.centers) ** 2) / (2 * self.sigma ** 2))


class SpatialBias(nn.Module):
    """Learned MLP that maps pairwise distance to per-head attention bias."""

    def __init__(self, num_heads, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, num_heads),
        )

    def forward(self, d):
        # d: (n, n) -> (n, n, num_heads)
        return self.net(d.unsqueeze(-1))


class GlobalEdgeAttentionASRL(nn.Module):
    """
    Global edge-aware attention with optional RBF distance encoding and
    learned spatial bias.

    forward signature matches train_amp_gt_asrl.py:
        layer(x, edge_index, edge_attr, batch, dist_list)
    where dist_list is a Python list of length num_graphs; each item is a
    (N_g, N_g) tensor (on CPU is fine, moved to device inside).
    """

    def __init__(
        self,
        hidden_channels=128,
        num_heads=4,
        edge_channels=1,
        info_mode="A1",
        edge_mode="B1",
        use_rbf=False,
        use_spatial_bias=False,
        rbf_num_centers=16,
        rbf_d_min=0.0,
        rbf_d_max=20.0,
        rbf_sigma_scale=1.0,
        spatial_bias_hidden=64,
        dropout=0.1,
    ):
        super().__init__()
        assert hidden_channels % num_heads == 0
        self.hidden_channels = hidden_channels
        self.num_heads = num_heads
        self.head_dim = hidden_channels // num_heads
        self.edge_channels = edge_channels
        self.info_mode = info_mode
        self.edge_mode = edge_mode
        self.use_rbf = use_rbf
        self.use_spatial_bias = use_spatial_bias
        self.dropout = dropout

        self.q_proj = nn.Linear(hidden_channels, hidden_channels)
        self.k_proj = nn.Linear(hidden_channels, hidden_channels)
        self.v_proj = nn.Linear(hidden_channels, hidden_channels)
        self.o_proj = nn.Linear(hidden_channels, hidden_channels)

        self.edge_phi = nn.Linear(edge_channels, num_heads, bias=False)

        if use_rbf:
            self.rbf = RBFEncoding(rbf_num_centers, rbf_d_min, rbf_d_max, rbf_sigma_scale)
            self.rbf_proj = nn.Linear(rbf_num_centers, num_heads, bias=False)
        if use_spatial_bias:
            self.spatial_bias = SpatialBias(num_heads, spatial_bias_hidden)

        self.norm1 = nn.LayerNorm(hidden_channels)
        self.norm2 = nn.LayerNorm(hidden_channels)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels * 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels * 4, hidden_channels),
        )

    def forward(self, x, edge_index, edge_attr, batch, dist_list):
        num_graphs = int(batch.max().item()) + 1
        device = x.device
        out = torch.zeros_like(x)

        if dist_list is None:
            raise ValueError(
                "dist_list is required. Provide a list of per-graph (N_g, N_g) "
                "distance tensors, one per graph in the batch."
            )
        if len(dist_list) != num_graphs:
            raise ValueError(
                f"len(dist_list)={len(dist_list)} != num_graphs={num_graphs}."
            )

        for g in range(num_graphs):
            node_mask = batch == g
            idx = node_mask.nonzero(as_tuple=False).view(-1)
            n = idx.numel()
            if n == 0:
                continue

            xg = x[idx]
            dist_g = dist_list[g].to(device)
            if dist_g.shape[0] != n or dist_g.shape[1] != n:
                raise ValueError(
                    f"dist_list[{g}] shape {tuple(dist_g.shape)} != ({n}, {n})."
                )

            edge_mask = node_mask[edge_index[0]] & node_mask[edge_index[1]]
            ei = edge_index[:, edge_mask]
            ea = edge_attr[edge_mask]

            if ei.numel() > 0:
                global_to_local = torch.full((x.size(0),), -1, dtype=torch.long, device=device)
                global_to_local[idx] = torch.arange(n, device=device)
                ei_local = global_to_local[ei]
            else:
                ei_local = ei

            if self.edge_mode == "B0":
                ea_used = torch.ones_like(ea)
            elif self.edge_mode == "B1":
                ea_used = ea
            else:
                raise ValueError(f"Unknown edge_mode: {self.edge_mode}")

            q = self.q_proj(xg).view(n, self.num_heads, self.head_dim)
            k = self.k_proj(xg).view(n, self.num_heads, self.head_dim)
            v = self.v_proj(xg).view(n, self.num_heads, self.head_dim)

            scores = torch.einsum("nhd,mhd->hnm", q, k) / (self.head_dim ** 0.5)

            if self.info_mode == "A0":
                mask = torch.full((n, n), float("-inf"), device=device)
                if ei_local.numel() > 0:
                    mask[ei_local[0], ei_local[1]] = 0.0
                scores = scores + mask.unsqueeze(0)
            elif self.info_mode == "A1":
                pass
            else:
                raise ValueError(f"Unknown info_mode: {self.info_mode}")

            if ea_used.numel() > 0:
                bias = self.edge_phi(ea_used)
                bias_full = torch.zeros(n, n, self.num_heads, device=device)
                bias_full[ei_local[0], ei_local[1]] = bias
                scores = scores + bias_full.permute(2, 0, 1)

            if self.use_rbf:
                rbf_bias = self.rbf_proj(self.rbf(dist_g))   # (n, n, H)
                scores = scores + rbf_bias.permute(2, 0, 1)
            if self.use_spatial_bias:
                sb = self.spatial_bias(dist_g)               # (n, n, H)
                scores = scores + sb.permute(2, 0, 1)

            attn = F.softmax(scores, dim=-1)
            attn = F.dropout(attn, p=self.dropout, training=self.training)

            ctx = torch.einsum("hnm,mhd->nhd", attn, v).reshape(n, self.hidden_channels)
            ctx = self.o_proj(ctx)

            xg = self.norm1(xg + ctx)
            xg = self.norm2(xg + self.ffn(xg))
            out[idx] = xg

        return out