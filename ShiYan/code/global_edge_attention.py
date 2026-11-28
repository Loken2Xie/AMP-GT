import torch
import torch.nn as nn
import torch.nn.functional as F


class GlobalEdgeAttention(nn.Module):
    def __init__(
        self,
        hidden_channels=128,
        num_heads=4,
        edge_channels=1,
        info_mode="A1",
        edge_mode="B1",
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
        self.dropout = dropout

        self.q_proj = nn.Linear(hidden_channels, hidden_channels)
        self.k_proj = nn.Linear(hidden_channels, hidden_channels)
        self.v_proj = nn.Linear(hidden_channels, hidden_channels)
        self.o_proj = nn.Linear(hidden_channels, hidden_channels)

        self.edge_phi = nn.Linear(edge_channels, num_heads, bias=False)
        self.norm1 = nn.LayerNorm(hidden_channels)
        self.norm2 = nn.LayerNorm(hidden_channels)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels * 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels * 4, hidden_channels),
        )

    def forward(self, x, edge_index, edge_attr, batch):
        num_graphs = int(batch.max().item()) + 1
        device = x.device
        out = torch.zeros_like(x)

        for g in range(num_graphs):
            node_mask = batch == g
            idx = node_mask.nonzero(as_tuple=False).view(-1)
            n = idx.numel()
            if n == 0:
                continue

            xg = x[idx]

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

            attn = F.softmax(scores, dim=-1)
            attn = F.dropout(attn, p=self.dropout, training=self.training)

            ctx = torch.einsum("hnm,mhd->nhd", attn, v).reshape(n, self.hidden_channels)
            ctx = self.o_proj(ctx)

            xg = self.norm1(xg + ctx)
            xg = self.norm2(xg + self.ffn(xg))
            out[idx] = xg

        return out