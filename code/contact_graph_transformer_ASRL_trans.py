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
from torch_geometric.nn import global_mean_pool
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


# ============================================================
# 全局缓存：pid -> (N, N) dist matrix (CPU tensor)
# 彻底避开 PyG collate 对大小不一 tensor 的拼接
# ============================================================
_DIST_CACHE = {}


def _as_pid_list(v):
    if isinstance(v, (list, tuple)):
        return list(v)
    return [v]


# ============================================================
# Layers（与原版一致）
# ============================================================
class RBFEncoding(nn.Module):
    def __init__(self, num_centers=16, d_min=0.0, d_max=20.0, sigma_scale=1.0):
        super().__init__()
        centers = torch.linspace(d_min, d_max, num_centers)
        self.register_buffer("centers", centers)
        sigma = (d_max - d_min) / max(num_centers - 1, 1) * sigma_scale
        self.register_buffer("sigma", torch.tensor(float(sigma)))

    def forward(self, d):
        return torch.exp(-((d.unsqueeze(-1) - self.centers) ** 2) / (2 * self.sigma ** 2))


class SpatialBias(nn.Module):
    def __init__(self, num_heads, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, num_heads),
        )

    def forward(self, d):
        return self.net(d.unsqueeze(-1))


class GlobalEdgeAttentionASRL(nn.Module):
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
        """
        dist_list: Python list, length = num_graphs, each item (N_g, N_g) tensor.
        """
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
            dist_g = dist_list[g].to(device)
            if dist_g.shape[0] != n:
                raise RuntimeError(
                    f"dist_list[{g}] shape {tuple(dist_g.shape)} != n={n}. "
                    f"Cache pid order mismatch."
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
                rbf_bias = self.rbf_proj(self.rbf(dist_g))
                scores = scores + rbf_bias.permute(2, 0, 1)
            if self.use_spatial_bias:
                sb = self.spatial_bias(dist_g)
                scores = scores + sb.permute(2, 0, 1)

            attn = F.softmax(scores, dim=-1)
            attn = F.dropout(attn, p=self.dropout, training=self.training)

            ctx = torch.einsum("hnm,mhd->nhd", attn, v).reshape(n, self.hidden_channels)
            ctx = self.o_proj(ctx)

            xg = self.norm1(xg + ctx)
            xg = self.norm2(xg + self.ffn(xg))
            out[idx] = xg

        return out


class AMPGTASRL(nn.Module):
    def __init__(
        self,
        in_channels=1280,
        hidden_channels=128,
        num_layers=2,
        num_heads=4,
        edge_channels=1,
        num_classes=2,
        info_mode="A1",
        edge_mode="B1",
        noise_std=0.1,
        use_rbf=False,
        use_spatial_bias=False,
        rbf_num_centers=16,
        rbf_d_min=0.0,
        rbf_d_max=20.0,
        rbf_sigma_scale=1.0,
        spatial_bias_hidden=64,
    ):
        super().__init__()
        self.noise_std = noise_std
        self.initial_lin = nn.Linear(in_channels, hidden_channels)
        self.layers = nn.ModuleList([
            GlobalEdgeAttentionASRL(
                hidden_channels=hidden_channels,
                num_heads=num_heads,
                edge_channels=edge_channels,
                info_mode=info_mode,
                edge_mode=edge_mode,
                use_rbf=use_rbf,
                use_spatial_bias=use_spatial_bias,
                rbf_num_centers=rbf_num_centers,
                rbf_d_min=rbf_d_min,
                rbf_d_max=rbf_d_max,
                rbf_sigma_scale=rbf_sigma_scale,
                spatial_bias_hidden=spatial_bias_hidden,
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
        x = data.x
        edge_index = data.edge_index
        edge_attr = data.edge_attr
        batch = data.batch

        pids = _as_pid_list(data.protein_id)
        num_graphs = int(batch.max().item()) + 1
        if len(pids) != num_graphs:
            raise RuntimeError(
                f"len(protein_id)={len(pids)} != num_graphs={num_graphs}."
            )
        dist_list = []
        for pid in pids:
            if pid not in _DIST_CACHE:
                raise KeyError(f"pid '{pid}' not in _DIST_CACHE.")
            dist_list.append(_DIST_CACHE[pid])

        x = F.relu(self.initial_lin(x))
        if self.training and self.noise_std > 0:
            x = x + torch.randn_like(x) * self.noise_std
        for layer in self.layers:
            x = layer(x, edge_index, edge_attr, batch, dist_list)
        x = global_mean_pool(x, batch)
        return self.classifier(x)


# ============================================================
# Dataset: dist_matrix 不进 Data，预加载到 _DIST_CACHE
# ============================================================
class ProteinGraphDataset(Dataset):
    def __init__(self, esm2_dir, edge_feat_dir, edge_idx_dir, dist_dir, label_dir,
                 index_suffix="_15A_index.txt", attr_suffix="_15A_attr.txt",
                 dist_suffix="_15A_dist.txt"):
        super().__init__()
        self.esm2_dir = esm2_dir
        self.edge_feat_dir = edge_feat_dir
        self.edge_idx_dir = edge_idx_dir
        self.dist_dir = dist_dir
        self.label_dir = label_dir
        self.index_suffix = index_suffix
        self.attr_suffix = attr_suffix
        self.dist_suffix = dist_suffix

        self._load_labels()
        esm2_files = glob(os.path.join(self.esm2_dir, "*.npy"))
        feature_names = {os.path.basename(f).replace(".npy", "") for f in esm2_files}

        valid = []
        for name in feature_names.intersection(self.label_map.keys()):
            p_idx = os.path.join(self.edge_idx_dir, f"{name}{self.index_suffix}")
            p_attr = os.path.join(self.edge_feat_dir, f"{name}{self.attr_suffix}")
            p_dist = os.path.join(self.dist_dir, f"{name}{self.dist_suffix}")
            if os.path.exists(p_idx) and os.path.exists(p_attr) and os.path.exists(p_dist):
                valid.append(name)
        self.file_names_list = sorted(valid)
        if not self.file_names_list:
            raise FileNotFoundError("No matched feature/label/edge/dist files found.")

        self.labels = np.array([self.label_map[n] for n in self.file_names_list],
                               dtype=np.int64)

        # ---- 预加载 dist_matrix 到全局缓存 ----
        _DIST_CACHE.clear()
        for name in self.file_names_list:
            p_dist = os.path.join(self.dist_dir, f"{name}{self.dist_suffix}")
            d = np.loadtxt(p_dist, delimiter=",", dtype=np.float32)
            if d.ndim != 2 or d.shape[0] != d.shape[1]:
                raise ValueError(f"{name}: dist_matrix shape {d.shape} invalid.")
            _DIST_CACHE[name] = torch.from_numpy(d)
        print(f"[DIST_CACHE] loaded {len(_DIST_CACHE)} entries.")

    def _load_labels(self):
        self.label_map = {}
        for f in glob(os.path.join(self.label_dir, "*.npy")):
            base = os.path.basename(f).replace(".npy", "")
            if base.endswith("_labels"):
                base = base[: -len("_labels")]
            self.label_map[base] = int(np.load(f).item())

    def len(self):
        return len(self.file_names_list)

    @staticmethod
    def _load_edge_index(path):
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
        base_name = self.file_names_list[idx]

        x = torch.from_numpy(
            np.load(os.path.join(self.esm2_dir, f"{base_name}.npy"))
        ).float()
        if x.dim() == 1:
            x = x.unsqueeze(0)
        L = x.shape[0]

        edge_index = self._load_edge_index(
            os.path.join(self.edge_idx_dir, f"{base_name}{self.index_suffix}")
        )
        E = edge_index.shape[1]

        edge_attr = torch.from_numpy(
            np.loadtxt(os.path.join(self.edge_feat_dir, f"{base_name}{self.attr_suffix}"),
                       delimiter=",", dtype=np.float32)
        ).float().reshape(-1, 1)

        d = _DIST_CACHE.get(base_name)
        if d is None:
            raise KeyError(f"{base_name}: dist not in cache.")
        if d.shape[0] != L:
            raise ValueError(
                f"{base_name}: dist_matrix N {d.shape[0]} != x L {L}"
            )
        if edge_attr.shape[0] != E:
            raise ValueError(f"{base_name}: edge_attr rows {edge_attr.shape[0]} != E {E}")
        if E > 0 and int(edge_index.max().item()) >= L:
            raise ValueError(
                f"{base_name}: edge_index max {int(edge_index.max().item())} >= L {L}"
            )

        y = torch.tensor([self.label_map[base_name]], dtype=torch.long)
        # dist_matrix 不进 Data，forward 通过 _DIST_CACHE + protein_id 取
        return Data(x=x, edge_index=edge_index, edge_attr=edge_attr,
                    y=y, protein_id=base_name)


# ============================================================
# Train / Eval（与原版一致）
# ============================================================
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


def main(args):
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Config: info={args.info_mode}, edge={args.edge_mode}, "
          f"RBF={args.use_rbf}, SpatialBias={args.use_spatial_bias}")
    os.makedirs(args.csv_out_dir, exist_ok=True)
    os.makedirs(args.weights_out_dir, exist_ok=True)

    full_dataset = ProteinGraphDataset(
        esm2_dir=args.esm2_dir,
        edge_feat_dir=args.edge_feat_dir,
        edge_idx_dir=args.edge_idx_dir,
        dist_dir=args.dist_dir,
        label_dir=args.label_dir,
        index_suffix=args.index_suffix,
        attr_suffix=args.attr_suffix,
        dist_suffix=args.dist_suffix,
    )
    print(f"Total samples: {len(full_dataset)}")

    labels = full_dataset.labels
    all_repeats = []

    for rep in range(args.n_repeats):
        print(f"\n===== Repeat {rep + 1}/{args.n_repeats} =====")
        skf = StratifiedKFold(n_splits=args.n_splits, shuffle=True,
                              random_state=args.seed + rep)
        rep_results = []

        for fold, (train_idx, test_idx) in enumerate(skf.split(np.zeros(len(labels)), labels)):
            fold_num = fold + 1
            print(f"\n--- Repeat {rep + 1} | Fold {fold_num}/{args.n_splits} ---")

            test_subset = Subset(full_dataset, test_idx)
            train_pool_subset = Subset(full_dataset, train_idx)
            train_pool_labels = labels[train_idx]

            inner_skf = StratifiedKFold(n_splits=5, shuffle=True,
                                        random_state=args.seed + rep + fold)
            inner_train_idx, inner_val_idx = next(
                inner_skf.split(np.zeros(len(train_pool_labels)), train_pool_labels)
            )
            train_subset = Subset(train_pool_subset, inner_train_idx)
            val_subset = Subset(train_pool_subset, inner_val_idx)

            train_loader = DataLoader(train_subset, batch_size=args.batch_size, shuffle=True)
            val_loader = DataLoader(val_subset, batch_size=args.batch_size, shuffle=False)
            test_loader = DataLoader(test_subset, batch_size=args.batch_size, shuffle=False)

            model = AMPGTASRL(
                in_channels=1280,
                hidden_channels=args.hidden_channels,
                num_layers=args.num_layers,
                num_heads=args.num_heads,
                edge_channels=1,
                num_classes=2,
                info_mode=args.info_mode,
                edge_mode=args.edge_mode,
                noise_std=args.noise_std,
                use_rbf=args.use_rbf,
                use_spatial_bias=args.use_spatial_bias,
                rbf_num_centers=args.rbf_num_centers,
                rbf_d_min=args.rbf_d_min,
                rbf_d_max=args.rbf_d_max,
                rbf_sigma_scale=args.rbf_sigma_scale,
                spatial_bias_hidden=args.spatial_bias_hidden,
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
                print(f"  Epoch {epoch:02d} | train_loss={train_loss:.4f} "
                      f"val_loss={val_loss:.4f} val_mcc={val_mcc:.4f}")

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
                "Config": f"{args.info_mode}{args.edge_mode}"
                          f"{'_RBF' if args.use_rbf else ''}"
                          f"{'_SB' if args.use_spatial_bias else ''}",
            })
            print(f"  Test @thr={best_threshold:.2f} | MCC={fold_metrics['MCC']:.4f} "
                  f"ACC={fold_metrics['ACC']:.4f} SN={fold_metrics['SN']:.4f} "
                  f"SP={fold_metrics['SP']:.4f} F1={fold_metrics['F1']:.4f} "
                  f"AUC={fold_metrics['AUC']:.4f}")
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
    out_csv = os.path.join(args.csv_out_dir, "amp_gt_asrl_5x5cv_results.csv")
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
        os.path.join(args.csv_out_dir, "amp_gt_asrl_5x5cv_summary.csv"),
        index=False, float_format="%.4f",
    )
    print("\n===== 5x5 CV summary =====")
    for k, v in summary.items():
        print(f"{k}: {v:.4f}")
    print(f"\nPer-fold results: {out_csv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AMP-GT with ASRL (RBF + SpatialBias)")
    parser.add_argument("--esm2_dir", type=str, required=True)
    parser.add_argument("--edge_feat_dir", type=str, required=True)
    parser.add_argument("--edge_idx_dir", type=str, required=True)
    parser.add_argument("--dist_dir", type=str, required=True)
    parser.add_argument("--label_dir", type=str, required=True)
    parser.add_argument("--csv_out_dir", type=str, default="./results_asrl")
    parser.add_argument("--weights_out_dir", type=str, default="./weights_asrl")

    parser.add_argument("--index_suffix", type=str, default="_15A_index.txt")
    parser.add_argument("--attr_suffix", type=str, default="_15A_attr.txt")
    parser.add_argument("--dist_suffix", type=str, default="_15A_dist.txt")

    parser.add_argument("--info_mode", type=str, choices=["A0", "A1"], default="A1")
    parser.add_argument("--edge_mode", type=str, choices=["B0", "B1"], default="B1")

    parser.add_argument("--use_rbf", action="store_true")
    parser.add_argument("--use_spatial_bias", action="store_true")
    parser.add_argument("--rbf_num_centers", type=int, default=16)
    parser.add_argument("--rbf_d_min", type=float, default=0.0)
    parser.add_argument("--rbf_d_max", type=float, default=20.0)
    parser.add_argument("--rbf_sigma_scale", type=float, default=1.0)
    parser.add_argument("--spatial_bias_hidden", type=int, default=64)

    parser.add_argument("--noise_std", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--n_splits", type=int, default=5)
    parser.add_argument("--n_repeats", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--hidden_channels", type=int, default=128)
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--num_heads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    main(args)