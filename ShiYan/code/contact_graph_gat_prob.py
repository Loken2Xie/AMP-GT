# -*- coding: utf-8 -*-
import os
import argparse
from glob import glob

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data, Dataset, DataLoader
from torch_geometric.nn import global_mean_pool, GATConv   # <-- changed
from tqdm import tqdm

# from contact_graph_transformer_trans import AMPGTGlobal   # <-- removed


# --------------------------
# GAT ablation model (must mirror the training script exactly)
# --------------------------
class AMPGTGlobal(nn.Module):
    """
    Ablation: replace GlobalEdgeAttention with PyG GATConv.
    info_mode / edge_mode are kept only for CLI compatibility and are ignored.
    """
    def __init__(
        self,
        in_channels=1280,
        hidden_channels=128,
        num_layers=2,
        num_heads=4,
        edge_channels=1,
        num_classes=2,
        info_mode="A1",           # ignored
        edge_mode="B1",           # ignored
        noise_std=0.0,
        use_edge_attr=True,       # ablation switch
    ):
        super().__init__()
        self.noise_std = noise_std
        self.use_edge_attr = use_edge_attr
        self.initial_lin = nn.Linear(in_channels, hidden_channels)

        edge_dim = edge_channels if use_edge_attr else None
        self.layers = nn.ModuleList([
            GATConv(
                in_channels=hidden_channels,
                out_channels=hidden_channels,
                heads=num_heads,
                concat=False,
                edge_dim=edge_dim,
            )
            for _ in range(num_layers)
        ])

        self.classifier = nn.Sequential(
            nn.Linear(hidden_channels, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        x = F.relu(self.initial_lin(x))
        if self.training and self.noise_std > 0:
            x = x + torch.randn_like(x) * self.noise_std
        for layer in self.layers:
            if self.use_edge_attr:
                x = layer(x, edge_index, data.edge_attr)
            else:
                x = layer(x, edge_index)
            x = F.relu(x)
        x = global_mean_pool(x, batch)
        return self.classifier(x)


class InferenceDataset(Dataset):
    def __init__(self, esm2_dir, edge_idx_dir, edge_feat_dir,
                 index_suffix="_15A_index.txt", attr_suffix="_15A_attr.txt",
                 strict=True):
        super().__init__()

        self.esm2_dir = esm2_dir
        self.edge_idx_dir = edge_idx_dir
        self.edge_feat_dir = edge_feat_dir
        self.index_suffix = index_suffix
        self.attr_suffix = attr_suffix
        self.strict = strict

        esm2_files = glob(os.path.join(self.esm2_dir, "*.npy"))
        self.protein_ids = sorted(
            os.path.basename(f).replace(".npy", "") for f in esm2_files
        )
        if not self.protein_ids:
            raise FileNotFoundError(f"No .npy files in {self.esm2_dir}")

    def len(self):
        return len(self.protein_ids)

    @staticmethod
    def _load_edge_index(path):
        """Load edge_index and normalize to shape (2, E)."""
        arr = np.loadtxt(path, delimiter=",", dtype=np.int64)
        if arr.ndim == 1:
            if arr.shape[0] != 2:
                raise ValueError(f"{path}: unexpected shape {arr.shape}")
            arr = arr.reshape(2, 1)
        else:
            if arr.shape[0] == 2:
                pass                 # already (2, E)
            elif arr.shape[1] == 2:
                arr = arr.T          # (E, 2) -> (2, E)
            else:
                raise ValueError(
                    f"{path}: unexpected shape {arr.shape}, expected (2,E) or (E,2)"
                )
        return torch.from_numpy(arr).long()

    def get(self, idx):
        pid = self.protein_ids[idx]

        # --- node features ---
        x = torch.from_numpy(
            np.load(os.path.join(self.esm2_dir, f"{pid}.npy"))
        ).float()
        if x.dim() == 1:
            x = x.unsqueeze(0)
        L = x.shape[0]

        # --- edge index ---
        idx_path = os.path.join(self.edge_idx_dir, f"{pid}{self.index_suffix}")
        if not os.path.exists(idx_path):
            raise FileNotFoundError(f"Edge index not found: {idx_path}")
        edge_index = self._load_edge_index(idx_path)
        E = edge_index.shape[1]

        # --- edge attr ---
        attr_path = os.path.join(self.edge_feat_dir, f"{pid}{self.attr_suffix}")
        if not os.path.exists(attr_path):
            raise FileNotFoundError(f"Edge attr not found: {attr_path}")
        edge_attr = torch.from_numpy(
            np.loadtxt(attr_path, delimiter=",", dtype=np.float32)
        ).float().reshape(-1, 1)

        # --- consistency checks ---
        if edge_attr.shape[0] != E:
            raise ValueError(
                f"{pid}: edge_attr rows ({edge_attr.shape[0]}) != num edges ({E}). "
                f"Make sure *_index.txt and *_attr.txt come from the same run."
            )
        if E > 0:
            max_idx = int(edge_index.max().item())
            if max_idx >= L:
                msg = (
                    f"{pid}: edge_index max node index ({max_idx}) >= "
                    f"num residues in ESM2 feature ({L}). "
                    f"Graph construction dropped residues or features misaligned."
                )
                if self.strict:
                    raise ValueError(msg)
                else:
                    print(f"[WARN] {msg}")

        y = torch.tensor([0], dtype=torch.long)
        return Data(x=x, edge_index=edge_index, edge_attr=edge_attr,
                    y=y, protein_id=pid)


def load_state_dict_safely(model, path, device):
    try:
        state = torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        state = torch.load(path, map_location=device)

    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]

    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        print(f"[WARN] missing keys ({len(missing)}): {missing[:10]} ...")
    if unexpected:
        print(f"[WARN] unexpected keys ({len(unexpected)}): {unexpected[:10]} ...")
    if not missing and not unexpected:
        print("[OK] weights loaded exactly")
    return model


def _as_list(v):
    """Make sure DataLoader-collated attribute is iterable per sample."""
    if isinstance(v, (list, tuple)):
        return list(v)
    return [v]


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Config: info_mode={args.info_mode}, edge_mode={args.edge_mode}, "
          f"use_edge_attr={args.gat_use_edge_attr}, strict={args.strict}")
    os.makedirs(args.output_dir, exist_ok=True)

    # ---- model ----
    model = AMPGTGlobal(
        in_channels=args.node_features,
        hidden_channels=args.hidden_dim,
        num_layers=args.num_encoder_layers,
        num_heads=args.num_heads,
        edge_channels=args.edge_features,
        num_classes=2,
        info_mode=args.info_mode,
        edge_mode=args.edge_mode,
        noise_std=0.0,
        use_edge_attr=args.gat_use_edge_attr,   # <-- ablation switch
    ).to(device)
    model = load_state_dict_safely(model, args.model_weights_path, device)
    model.eval()

    # ---- dataset ----
    ds = InferenceDataset(
        esm2_dir=args.esm2_features_dir,
        edge_idx_dir=args.edge_indices_dir,
        edge_feat_dir=args.edge_features_dir,
        index_suffix=args.index_suffix,
        attr_suffix=args.attr_suffix,
        strict=args.strict,
    )
    print(f"Total proteins: {len(ds)}")
    print(f"Suffix: index='{args.index_suffix}', attr='{args.attr_suffix}'")

    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False)

    # ---- inference ----
    rows = []
    with torch.no_grad():
        for data in tqdm(loader, desc="Inference"):
            data = data.to(device)
            out = model(data)
            probs = torch.softmax(out, dim=1)[:, 1]
            logits = out[:, 1]

            pids = _as_list(data.protein_id)
            for pid, logit, prob in zip(
                pids,
                logits.cpu().numpy(),
                probs.cpu().numpy(),
            ):
                pred_label = 1 if prob >= args.threshold else 0
                rows.append([pid, float(logit), float(prob), int(pred_label)])

    df = pd.DataFrame(rows, columns=["protein_id", "logit", "prob", "pred_label"])
    out_csv = os.path.join(args.output_dir, "predictions.csv")
    df.to_csv(out_csv, index=False)
    print(f"[OK] predictions saved to {out_csv} ({len(df)} rows)")
    print(df.head())
    print(f"[INFO] pred_label == 1: {(df['pred_label'] == 1).sum()} / {len(df)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Inference for GAT ablation of AMPGTGlobal (AMP-GT-Contact, 15A graph)"
    )
    parser.add_argument("--model_weights_path", type=str, required=True)
    parser.add_argument("--esm2_features_dir", type=str, required=True)
    parser.add_argument("--edge_features_dir", type=str, required=True)
    parser.add_argument("--edge_indices_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)

    parser.add_argument("--info_mode", type=str, choices=["A0", "A1"], default="A1",
                        help="Kept for CLI compatibility; ignored by GAT ablation.")
    parser.add_argument("--edge_mode", type=str, choices=["B0", "B1"], default="B1",
                        help="Kept for CLI compatibility; ignored by GAT ablation.")

    # ablation switch: True -> GATConv(edge_dim=1) (main ablation, info aligned)
    #                  False -> plain GATConv (no edge strength)
    parser.add_argument("--gat_use_edge_attr", action="store_true", default=True,
                        help="Use edge_attr via GATConv(edge_dim). Default True.")
    parser.add_argument("--no_gat_use_edge_attr", dest="gat_use_edge_attr",
                        action="store_false",
                        help="Plain GAT without edge strength.")

    # 15A 默认后缀
    parser.add_argument("--index_suffix", type=str, default="_15A_index.txt")
    parser.add_argument("--attr_suffix", type=str, default="_15A_attr.txt")

    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--num_encoder_layers", type=int, default=2)
    parser.add_argument("--num_heads", type=int, default=4)
    parser.add_argument("--node_features", type=int, default=1280)
    parser.add_argument("--edge_features", type=int, default=1)
    parser.add_argument("--threshold", type=float, default=0.5)

    parser.add_argument("--strict", action="store_true", default=True)
    parser.add_argument("--no-strict", dest="strict", action="store_false")

    args = parser.parse_args()
    main(args)