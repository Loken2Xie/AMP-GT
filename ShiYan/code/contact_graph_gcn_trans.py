# -*- coding: utf-8 -*-
import os
import random
import argparse
from glob import glob

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Subset
from torch_geometric.data import Data, Dataset, DataLoader
from torch_geometric.nn import global_mean_pool, GCNConv
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import matthews_corrcoef, roc_auc_score, confusion_matrix
from tqdm import tqdm


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# --------------------------
# Dataset
# --------------------------
class ProteinGraphDataset(Dataset):
    def __init__(self, esm2_dir, edge_feat_dir, edge_idx_dir, label_dir,
                 strict=True):
        self.esm2_dir = esm2_dir
        self.edge_feat_dir = edge_feat_dir
        self.edge_idx_dir = edge_idx_dir
        self.label_dir = label_dir
        self.strict = strict

        self._load_labels()

        esm2_files = glob(os.path.join(self.esm2_dir, "*.npy"))
        feature_names = {os.path.basename(f).replace(".npy", "") for f in esm2_files}
        self.file_names_list = sorted(list(feature_names.intersection(self.label_map.keys())))

        if not self.file_names_list:
            raise FileNotFoundError("No matched feature/label files found.")

        self.labels = np.array([self.label_map[n] for n in self.file_names_list], dtype=np.int64)
        super().__init__()

    def _load_labels(self):
        self.label_map = {}
        label_files = glob(os.path.join(self.label_dir, "*.npy"))
        if not label_files:
            raise FileNotFoundError(f"No label files in {self.label_dir}.")
        for f in label_files:
            base = os.path.basename(f).replace(".npy", "")
            if base.endswith("_labels"):
                base = base[: -len("_labels")]
            self.label_map[base] = int(np.load(f).item())

    def len(self):
        return len(self.file_names_list)

    def _load_edge_index(self, base_name):
        """Load edge_index and normalize to shape (2, E)."""
        idx_paths = glob(os.path.join(self.edge_idx_dir, f"{base_name}_*_index.txt"))
        if not idx_paths:
            raise FileNotFoundError(f"Edge index not found for {base_name}.")
        arr = np.loadtxt(idx_paths[0], delimiter=",", dtype=np.int64)

        # Normalize to (2, E)
        if arr.ndim == 1:
            if arr.shape[0] != 2:
                raise ValueError(
                    f"Edge index file {idx_paths[0]} has unexpected shape {arr.shape}."
                )
            arr = arr.reshape(2, 1)
        else:
            if arr.shape[0] == 2:
                pass  # (2, E) ok
            elif arr.shape[1] == 2:
                arr = arr.T
            else:
                raise ValueError(
                    f"Edge index file {idx_paths[0]} has unexpected shape {arr.shape}, "
                    f"expected (2, E) or (E, 2)."
                )
        return torch.from_numpy(arr).long()

    def get(self, idx):
        base_name = self.file_names_list[idx]

        # --- node features ---
        x_np = np.load(os.path.join(self.esm2_dir, f"{base_name}.npy"))
        x = torch.from_numpy(x_np).float()
        if x.dim() == 1:
            x = x.unsqueeze(0)   # (1280,) -> (1, 1280)
        L = x.shape[0]

        # --- edge index ---
        edge_index = self._load_edge_index(base_name)
        E = edge_index.shape[1]

        # --- edge attr ---
        attr_paths = glob(os.path.join(self.edge_feat_dir, f"{base_name}_*_attr.txt"))
        if not attr_paths:
            raise FileNotFoundError(f"Edge attr not found for {base_name}.")
        edge_attr = torch.from_numpy(
            np.loadtxt(attr_paths[0], delimiter=",", dtype=np.float32)
        ).float().reshape(-1, 1)

        # --- consistency checks ---
        if edge_attr.shape[0] != E:
            raise ValueError(
                f"{base_name}: edge_attr rows ({edge_attr.shape[0]}) != num edges ({E}). "
                f"Check that *_index.txt and *_attr.txt come from the same run."
            )
        if E > 0:
            max_node_idx = int(edge_index.max().item())
            if max_node_idx >= L:
                msg = (
                    f"{base_name}: edge_index max node index ({max_node_idx}) "
                    f">= num residues in ESM2 feature ({L}). "
                    f"This usually means some residues were dropped during graph "
                    f"construction (e.g. invalid CA coords) but ESM2 features keep "
                    f"the full sequence. Either regenerate the graph without "
                    f"dropping residues, or align features to the residue map."
                )
                if self.strict:
                    raise ValueError(msg)
                else:
                    print(f"[WARN] {msg}")

        y = torch.tensor([self.label_map[base_name]], dtype=torch.long)
        return Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y)


# --------------------------
# Model (Ablation: GCN replaces GlobalEdgeAttention)
# --------------------------
class AMPGCN(nn.Module):
    """
    消融实验版本：将 GlobalEdgeAttention 替换为 GCNConv。
    保留相同的输入输出维度、隐藏层维度、层数、分类头和噪声正则，
    以确保对比公平。

    注意：
    - GCNConv 不使用 edge_attr（原始 GlobalEdgeAttention 支持边特征 B0/B1）。
      为公平对比，这里仍保留 edge_attr 在 Data 中，但 GCN 不会使用它。
    - GCNConv 不使用 attention heads 与 batch 级别的全局信息。
    - info_mode / edge_mode / num_heads 参数保留以兼容原接口，但 GCN 不生效。
    """
    def __init__(
        self,
        in_channels=1280,
        hidden_channels=128,
        num_layers=2,
        num_heads=4,          # 保留但不使用（GCN 无多头）
        edge_channels=1,      # 保留但不使用（GCN 无显式边特征）
        num_classes=2,
        info_mode="A1",       # 保留但不使用
        edge_mode="B1",       # 保留但不使用
        noise_std=0.1,
    ):
        super().__init__()
        self.noise_std = noise_std
        self.initial_lin = nn.Linear(in_channels, hidden_channels)
        # 用 GCNConv 替换 GlobalEdgeAttention
        self.layers = nn.ModuleList([
            GCNConv(hidden_channels, hidden_channels)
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
        # 与原始模型相同：先做线性投影 + ReLU
        x = F.relu(self.initial_lin(x))
        # 与原始模型相同：训练时加高斯噪声
        if self.training and self.noise_std > 0:
            x = x + torch.randn_like(x) * self.noise_std
        # 逐层 GCN（替代 GlobalEdgeAttention）
        for layer in self.layers:
            x = F.relu(layer(x, edge_index))
        # 与原始模型相同：全局平均池化 + 分类头
        x = global_mean_pool(x, batch)
        return self.classifier(x)


# --------------------------
# Train / Eval
# --------------------------
def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    for data in tqdm(loader, desc="Train", leave=False):
        data = data.to(device)
        optimizer.zero_grad()
        out = model(data)
        loss = criterion(out, data.y.view(-1))
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * data.num_graphs
    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    probs, preds, targets = [], [], []
    for data in tqdm(loader, desc="Eval", leave=False):
        data = data.to(device)
        out = model(data)
        loss = criterion(out, data.y.view(-1))
        total_loss += loss.item() * data.num_graphs
        probs.append(F.softmax(out, dim=1)[:, 1].cpu().numpy())
        preds.append(out.argmax(dim=1).cpu().numpy())
        targets.append(data.y.view(-1).cpu().numpy())
    return (
        total_loss / len(loader.dataset),
        np.concatenate(targets),
        np.concatenate(preds),
        np.concatenate(probs),
    )


def metrics_at_threshold(y_true, y_prob, threshold):
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sn = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    sp = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    acc = (tp + tn) / (tp + tn + fp + fn)
    return {
        "MCC": matthews_corrcoef(y_true, y_pred),
        "ACC": acc, "SN": sn, "SP": sp,
        "Precision": prec, "F1": f1,
        "AUC": roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else np.nan,
    }


def find_best_threshold(y_true, y_prob):
    best_t, best_mcc = 0.5, -1.0
    for t in np.linspace(0.01, 0.99, 99):
        mcc = matthews_corrcoef(y_true, (y_prob >= t).astype(int))
        if mcc > best_mcc:
            best_mcc, best_t = mcc, t
    return best_t, best_mcc


# --------------------------
# Main
# --------------------------
def main(args):
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Config: info_mode={args.info_mode}, edge_mode={args.edge_mode}, "
          f"noise_std={args.noise_std}, strict={args.strict}")
    print("[ABLATION] Using GCNConv instead of GlobalEdgeAttention")
    os.makedirs(args.csv_out_dir, exist_ok=True)
    os.makedirs(args.weights_out_dir, exist_ok=True)

    full_dataset = ProteinGraphDataset(
        esm2_dir=args.esm2_dir,
        edge_feat_dir=args.edge_feat_dir,
        edge_idx_dir=args.edge_idx_dir,
        label_dir=args.label_dir,
        strict=args.strict,
    )
    print(f"Total samples: {len(full_dataset)}")

    labels = full_dataset.labels
    all_repeats = []

    for rep in range(args.n_repeats):
        print(f"\n===== Repeat {rep + 1}/{args.n_repeats} =====")
        skf = StratifiedKFold(n_splits=args.n_splits, shuffle=True, random_state=args.seed + rep)
        rep_results = []

        for fold, (train_idx, test_idx) in enumerate(skf.split(np.zeros(len(labels)), labels)):
            fold_num = fold + 1
            print(f"\n--- Repeat {rep + 1} | Fold {fold_num}/{args.n_splits} ---")

            test_subset = Subset(full_dataset, test_idx)
            train_pool_subset = Subset(full_dataset, train_idx)
            train_pool_labels = labels[train_idx]

            inner_skf = StratifiedKFold(
                n_splits=5, shuffle=True, random_state=args.seed + rep + fold
            )
            inner_train_idx, inner_val_idx = next(
                inner_skf.split(np.zeros(len(train_pool_labels)), train_pool_labels)
            )

            train_subset = Subset(train_pool_subset, inner_train_idx)
            val_subset = Subset(train_pool_subset, inner_val_idx)

            train_loader = DataLoader(train_subset, batch_size=args.batch_size, shuffle=True)
            val_loader = DataLoader(val_subset, batch_size=args.batch_size, shuffle=False)
            test_loader = DataLoader(test_subset, batch_size=args.batch_size, shuffle=False)

            # 【消融】使用 GCN 模型替代 AMPGTGlobal
            model = AMPGCN(
                in_channels=1280,
                hidden_channels=args.hidden_channels,
                num_layers=args.num_layers,
                num_heads=args.num_heads,
                edge_channels=1,
                num_classes=2,
                info_mode=args.info_mode,
                edge_mode=args.edge_mode,
                noise_std=args.noise_std,
            ).to(device)

            criterion = nn.CrossEntropyLoss()
            optimizer = torch.optim.Adam(
                model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
            )

            best_val_mcc = -1.0
            best_state = None
            patience_counter = 0

            for epoch in range(1, args.epochs + 1):
                train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
                val_loss, y_val_true, y_val_pred, y_val_prob = evaluate(
                    model, val_loader, criterion, device
                )
                val_mcc = matthews_corrcoef(y_val_true, y_val_pred)
                print(
                    f"  Epoch {epoch:02d} | train_loss={train_loss:.4f} "
                    f"val_loss={val_loss:.4f} val_mcc={val_mcc:.4f}"
                )

                if val_mcc > best_val_mcc:
                    best_val_mcc = val_mcc
                    best_state = {k: v.detach().cpu().clone()
                                  for k, v in model.state_dict().items()}
                    patience_counter = 0
                else:
                    patience_counter += 1
                    if patience_counter >= args.patience:
                        print(f"  Early stopping at epoch {epoch}.")
                        break

            model.load_state_dict(best_state)

            _, y_val_true, _, y_val_prob = evaluate(model, val_loader, criterion, device)
            best_threshold, _ = find_best_threshold(y_val_true, y_val_prob)

            _, y_test_true, _, y_test_prob = evaluate(model, test_loader, criterion, device)
            fold_metrics = metrics_at_threshold(y_test_true, y_test_prob, best_threshold)
            fold_metrics.update({
                "Repeat": rep + 1, "Fold": fold_num,
                "Threshold": best_threshold, "Val_MCC": best_val_mcc,
            })
            print(
                f"  Test @thr={best_threshold:.2f} | "
                f"MCC={fold_metrics['MCC']:.4f} ACC={fold_metrics['ACC']:.4f} "
                f"SN={fold_metrics['SN']:.4f} SP={fold_metrics['SP']:.4f} "
                f"F1={fold_metrics['F1']:.4f} AUC={fold_metrics['AUC']:.4f}"
            )
            rep_results.append(fold_metrics)

            weight_path = os.path.join(
                args.weights_out_dir,
                f"rep{rep + 1}_fold{fold_num}_mcc_{fold_metrics['MCC']:.4f}.pt"
            )
            torch.save(best_state, weight_path)

        rep_df = pd.DataFrame(rep_results)
        rep_summary = rep_df.drop(columns=["Repeat", "Fold"]).mean(numeric_only=True).to_dict()
        print(f"\nRepeat {rep + 1} mean: MCC={rep_summary['MCC']:.4f} "
              f"ACC={rep_summary['ACC']:.4f}")
        all_repeats.append(rep_results)

    flat = [r for rep in all_repeats for r in rep]
    df = pd.DataFrame(flat)
    out_csv = os.path.join(args.csv_out_dir, "amp_gcn_5x5cv_results.csv")  # 改名以区分
    df.to_csv(out_csv, index=False, float_format="%.4f")

    summary = {
        "MCC_mean": df["MCC"].mean(), "MCC_std": df["MCC"].std(),
        "ACC_mean": df["ACC"].mean(), "ACC_std": df["ACC"].std(),
        "SN_mean": df["SN"].mean(), "SN_std": df["SN"].std(),
        "SP_mean": df["SP"].mean(), "SP_std": df["SP"].std(),
        "Precision_mean": df["Precision"].mean(), "Precision_std": df["Precision"].std(),
        "F1_mean": df["F1"].mean(), "F1_std": df["F1"].std(),
        "AUC_mean": df["AUC"].mean(), "AUC_std": df["AUC"].std(),
    }
    pd.DataFrame([summary]).to_csv(
        os.path.join(args.csv_out_dir, "amp_gcn_5x5cv_summary.csv"),  # 改名以区分
        index=False, float_format="%.4f",
    )
    print("\n===== 5x5 CV summary (GCN ablation) =====")
    for k, v in summary.items():
        print(f"{k}: {v:.4f}")
    print(f"\nPer-fold results: {out_csv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="AMP-GCN ablation (GCN replaces GlobalEdgeAttention, Gaussian noise kept)"
    )
    parser.add_argument("--esm2_dir", type=str, required=True)
    parser.add_argument("--edge_feat_dir", type=str, required=True)
    parser.add_argument("--edge_idx_dir", type=str, required=True)
    parser.add_argument("--label_dir", type=str, required=True)
    parser.add_argument("--csv_out_dir", type=str, default="./results_gcn")      # 改名
    parser.add_argument("--weights_out_dir", type=str, default="./weights_gcn")  # 改名
    parser.add_argument("--info_mode", type=str, choices=["A0", "A1"], default="A1")
    parser.add_argument("--edge_mode", type=str, choices=["B0", "B1"], default="B1")
    parser.add_argument("--noise_std", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--n_splits", type=int, default=5)
    parser.add_argument("--n_repeats", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--learning_rate", type=float, default=5e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--hidden_channels", type=int, default=128)
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--num_heads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--strict", action="store_true", default=True,
                        help="Raise error if edge_index max index >= num residues "
                             "in ESM2 feature (default: True).")
    parser.add_argument("--no-strict", dest="strict", action="store_false",
                        help="Only warn (not raise) on node-count mismatch.")
    args = parser.parse_args()
    main(args)