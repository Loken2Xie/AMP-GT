# -*- coding: utf-8 -*-
import os
import argparse
from glob import glob

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data, Dataset, DataLoader
from tqdm import tqdm

from contact_graph_transformer_trans import AMPGTGlobal


class InferenceDataset(Dataset):
    def __init__(self, esm2_dir, edge_idx_dir, edge_feat_dir,
                 index_suffix="_knn10_index.txt", attr_suffix="_knn10_attr.txt",
                 strict=True):
        super().__init__()          # ✅ 关键：初始化 PyG Dataset 基类（设置 _indices 等）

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
    # PyTorch >=2.6 建议显式 weights_only；state_dict 是纯张量字典，安全
    try:
        state = torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        # 老版本 PyTorch 没有 weights_only 参数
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
    os.makedirs(args.output_dir, exist_ok=True)

    # ---- resolve suffixes from edge_tag (kNN) ----
    if args.edge_tag is not None:
        index_suffix = f"_{args.edge_tag}_index.txt"
        attr_suffix = f"_{args.edge_tag}_attr.txt"
    else:
        index_suffix = args.index_suffix
        attr_suffix = args.attr_suffix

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
    ).to(device)
    model = load_state_dict_safely(model, args.model_weights_path, device)
    model.eval()

    # ---- dataset ----
    ds = InferenceDataset(
        esm2_dir=args.esm2_features_dir,
        edge_idx_dir=args.edge_indices_dir,
        edge_feat_dir=args.edge_features_dir,
        index_suffix=index_suffix,
        attr_suffix=attr_suffix,
        strict=args.strict,
    )
    print(f"Total proteins: {len(ds)}")
    print(f"Suffix: index='{index_suffix}', attr='{attr_suffix}'")

    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False)

    # ---- inference ----
    rows = []
    with torch.no_grad():
        for data in tqdm(loader, desc="Inference"):
            data = data.to(device)
            out = model(data)
            # softmax to match training-time probability semantics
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
        description="Inference for AMPGTGlobal (AMP-GT-Contact, kNN graph)"
    )
    parser.add_argument("--model_weights_path", type=str, required=True)
    parser.add_argument("--esm2_features_dir", type=str, required=True)
    parser.add_argument("--edge_features_dir", type=str, required=True)
    parser.add_argument("--edge_indices_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)

    parser.add_argument("--info_mode", type=str, choices=["A0", "A1"], default="A1")
    parser.add_argument("--edge_mode", type=str, choices=["B0", "B1"], default="B1")

    # kNN 便捷参数：传 --edge_tag knn10 即自动用 _knn10_index.txt / _knn10_attr.txt
    parser.add_argument("--edge_tag", type=str, default=None,
                        help="kNN graph tag, e.g. 'knn10' or 'knn10_15A'. "
                             "If set, overrides --index_suffix/--attr_suffix.")
    # 手动后缀（edge_tag 不传时生效）
    parser.add_argument("--index_suffix", type=str, default="_knn10_index.txt")
    parser.add_argument("--attr_suffix", type=str, default="_knn10_attr.txt")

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