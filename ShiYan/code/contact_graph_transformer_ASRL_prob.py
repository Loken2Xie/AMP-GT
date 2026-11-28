# -*- coding: utf-8 -*-
import os
import argparse
from glob import glob

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data, Dataset, DataLoader
from tqdm import tqdm

from contact_graph_transformer_ASRL_trans import AMPGTASRL, _DIST_CACHE, _as_pid_list


class InferenceDataset(Dataset):
    def __init__(self, esm2_dir, edge_idx_dir, edge_feat_dir, dist_dir,
                 index_suffix="_15A_index.txt", attr_suffix="_15A_attr.txt",
                 dist_suffix="_15A_dist.txt",
                 strict=True):
        super().__init__()          # ✅ 必须：初始化 PyG Dataset 基类（_indices 等）
        self.esm2_dir = esm2_dir
        self.edge_idx_dir = edge_idx_dir
        self.edge_feat_dir = edge_feat_dir
        self.dist_dir = dist_dir
        self.index_suffix = index_suffix
        self.attr_suffix = attr_suffix
        self.dist_suffix = dist_suffix
        self.strict = strict

        esm2_files = glob(os.path.join(self.esm2_dir, "*.npy"))
        self.protein_ids = sorted(
            os.path.basename(f).replace(".npy", "") for f in esm2_files
        )
        if not self.protein_ids:
            raise FileNotFoundError(f"No .npy files in {self.esm2_dir}")

        # ✅ 预加载 dist_matrix 到全局缓存（与训练脚本同一 _DIST_CACHE）
        _DIST_CACHE.clear()
        for pid in self.protein_ids:
            p = os.path.join(self.dist_dir, f"{pid}{self.dist_suffix}")
            if not os.path.exists(p):
                if self.strict:
                    raise FileNotFoundError(f"Dist matrix not found: {p}")
                continue
            d = np.loadtxt(p, delimiter=",", dtype=np.float32)
            if d.ndim != 2 or d.shape[0] != d.shape[1]:
                raise ValueError(f"{pid}: dist_matrix shape {d.shape} invalid")
            _DIST_CACHE[pid] = torch.from_numpy(d)
        print(f"[DIST_CACHE] loaded {len(_DIST_CACHE)} entries.")

    def len(self):
        return len(self.protein_ids)

    @staticmethod
    def _load_edge_index(path):
        """✅ 自动兼容 (2,E) 和 (E,2)"""
        arr = np.loadtxt(path, delimiter=",", dtype=np.int64)
        if arr.ndim == 1:
            if arr.shape[0] != 2:
                raise ValueError(f"{path}: unexpected shape {arr.shape}")
            arr = arr.reshape(2, 1)
        else:
            if arr.shape[0] == 2:
                pass
            elif arr.shape[1] == 2:
                arr = arr.T
            else:
                raise ValueError(f"{path}: unexpected shape {arr.shape}")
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
            raise ValueError(f"{pid}: edge_attr rows {edge_attr.shape[0]} != E {E}")
        d = _DIST_CACHE.get(pid)
        if d is None:
            raise KeyError(f"{pid}: dist not in cache.")
        if d.shape[0] != L:
            msg = (f"{pid}: dist_matrix N {d.shape[0]} != x L {L}")
            if self.strict:
                raise ValueError(msg)
            else:
                print(f"[WARN] {msg}")
        if E > 0 and int(edge_index.max().item()) >= L:
            msg = f"{pid}: edge_index max {int(edge_index.max().item())} >= L {L}"
            if self.strict:
                raise ValueError(msg)
            else:
                print(f"[WARN] {msg}")

        y = torch.tensor([0], dtype=torch.long)
        # ✅ dist_matrix 不进 Data，forward 通过 _DIST_CACHE + protein_id 取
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


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    os.makedirs(args.output_dir, exist_ok=True)

    # ---- model ----
    model = AMPGTASRL(
        in_channels=args.node_features,
        hidden_channels=args.hidden_dim,
        num_layers=args.num_encoder_layers,
        num_heads=args.num_heads,
        edge_channels=args.edge_features,
        num_classes=2,
        info_mode=args.info_mode,
        edge_mode=args.edge_mode,
        noise_std=0.0,
        use_rbf=args.use_rbf,
        use_spatial_bias=args.use_spatial_bias,
        rbf_num_centers=args.rbf_num_centers,
        rbf_d_min=args.rbf_d_min,
        rbf_d_max=args.rbf_d_max,
        rbf_sigma_scale=args.rbf_sigma_scale,
        spatial_bias_hidden=args.spatial_bias_hidden,
    ).to(device)
    model = load_state_dict_safely(model, args.model_weights_path, device)
    model.eval()

    # ---- dataset (also fills _DIST_CACHE) ----
    ds = InferenceDataset(
        esm2_dir=args.esm2_features_dir,
        edge_idx_dir=args.edge_indices_dir,
        edge_feat_dir=args.edge_features_dir,
        dist_dir=args.dist_dir,
        index_suffix=args.index_suffix,
        attr_suffix=args.attr_suffix,
        dist_suffix=args.dist_suffix,
        strict=args.strict,
    )
    print(f"Total proteins: {len(ds)}")
    print(f"Suffix: index='{args.index_suffix}', attr='{args.attr_suffix}', "
          f"dist='{args.dist_suffix}'")

    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False)

    # ---- inference ----
    rows = []
    with torch.no_grad():
        for data in tqdm(loader, desc="Inference"):
            data = data.to(device)
            out = model(data)
            # ✅ softmax 与训练一致（训练用 CrossEntropy + softmax）
            probs = torch.softmax(out, dim=1)[:, 1]
            logits = out[:, 1]

            pids = _as_pid_list(data.protein_id)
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
    parser = argparse.ArgumentParser(description="Inference for AMPGTASRL (AMP-GT with ASRL)")
    parser.add_argument("--model_weights_path", type=str, required=True)
    parser.add_argument("--esm2_features_dir", type=str, required=True)
    parser.add_argument("--edge_features_dir", type=str, required=True)
    parser.add_argument("--edge_indices_dir", type=str, required=True)
    parser.add_argument("--dist_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)

    parser.add_argument("--info_mode", type=str, choices=["A0", "A1"], default="A1")
    parser.add_argument("--edge_mode", type=str, choices=["B0", "B1"], default="B1")

    parser.add_argument("--use_rbf", action="store_true")
    parser.add_argument("--use_spatial_bias", action="store_true")
    parser.add_argument("--rbf_num_centers", type=int, default=16)
    parser.add_argument("--rbf_d_min", type=float, default=0.0)
    parser.add_argument("--rbf_d_max", type=float, default=20.0)
    parser.add_argument("--rbf_sigma_scale", type=float, default=1.0)
    parser.add_argument("--spatial_bias_hidden", type=int, default=64)

    parser.add_argument("--index_suffix", type=str, default="_15A_index.txt")
    parser.add_argument("--attr_suffix", type=str, default="_15A_attr.txt")
    parser.add_argument("--dist_suffix", type=str, default="_15A_dist.txt")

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