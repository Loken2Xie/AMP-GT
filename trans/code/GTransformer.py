# -*- coding: utf-8 -*-
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import argparse
import os
import sys
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from sklearn.model_selection import KFold

import pandas as pd
from sklearn.metrics import f1_score, matthews_corrcoef, roc_auc_score, accuracy_score


# ====================================================================
# [常量配置] 匹配您生成的接触图文件后缀和特征维度
# 假设您使用 8A 截止距离，且只生成了 1 个边特征 (1/距离)
# 请根据您实际生成的文件名修改后缀！
GRAPH_CUTOFF_SUFFIX = "_enhanced_8A"
EDGE_FEATURE_DIM = 1 
# ====================================================================


# --- 1. 工具函数 (用于 Graph Transformer) ---

def gather_nodes(nodes, neighbor_idx):
    """从节点特征中聚合邻居特征"""
    if nodes.dim() == 2:
        nodes = nodes.unsqueeze(0)

    batch_size, num_nodes, num_features = nodes.size()
    _, _, k_neighbors = neighbor_idx.size()

    # 创建有效邻居的掩码 (非 -1 索引)
    mask = (neighbor_idx != -1).float().unsqueeze(-1)

    # 替换 -1 为 0 以安全进行 gather 操作
    safe_neighbor_idx = torch.where(neighbor_idx != -1, neighbor_idx, torch.zeros_like(neighbor_idx)).long()

    safe_neighbor_idx_expanded = safe_neighbor_idx.unsqueeze(-1).expand(-1, -1, -1, num_features)
    nodes_expanded = nodes.unsqueeze(2).expand(-1, -1, k_neighbors, -1)

    # 聚合邻居特征
    gathered_nodes = torch.gather(nodes_expanded, dim=1, index=safe_neighbor_idx_expanded)

    # 应用掩码
    gathered_nodes = gathered_nodes * mask

    return gathered_nodes


def cat_neighbors_nodes(h_nodes, h_E, E_idx):
    """连接边特征和邻居节点特征"""
    h_neighbors = gather_nodes(h_nodes, E_idx)
    h_nn = torch.cat([h_E, h_neighbors], -1)
    return h_nn


# --- 2. Transformer 组件定义 (保持不变) ---

class Normalize(nn.Module):
    def __init__(self, features, epsilon=1e-6):
        super(Normalize, self).__init__()
        self.gain = nn.Parameter(torch.ones(features))
        self.bias = nn.Parameter(torch.zeros(features))
        self.epsilon = epsilon

    def forward(self, x, dim=-1):
        mu = x.mean(dim, keepdim=True)
        sigma = torch.sqrt(x.var(dim, keepdim=True) + self.epsilon)
        gain = self.gain
        bias = self.bias
        if dim != -1:
            shape = [1] * len(mu.size())
            shape[dim] = self.gain.size()[0]
            bias = bias.view(shape)
        return gain * (x - mu) / (sigma + self.epsilon) + bias


class PositionWiseFeedForward(nn.Module):
    def __init__(self, num_hidden, num_ff):
        super(PositionWiseFeedForward, self).__init__()
        self.W_in = nn.Linear(num_hidden, num_ff, bias=True)
        self.W_out = nn.Linear(num_ff, num_hidden, bias=True)

    def forward(self, h_V):
        h = F.relu(self.W_in(h_V))
        h = self.W_out(h)
        return h


class NeighborAttention(nn.Module):
    def __init__(self, num_hidden, num_in, num_heads=4):
        super(NeighborAttention, self).__init__()
        self.num_heads = num_heads
        self.num_hidden = num_hidden
        self.W_Q = nn.Linear(num_hidden, num_hidden, bias=False)
        self.W_K = nn.Linear(num_in, num_hidden, bias=False)
        self.W_V = nn.Linear(num_in, num_hidden, bias=False)
        self.W_O = nn.Linear(num_hidden, num_hidden, bias=False)

    def _masked_softmax(self, attend_logits, mask_attend, dim=-1):
        negative_inf = np.finfo(np.float32).min
        device = attend_logits.device
        attend_logits = torch.where(mask_attend > 0, attend_logits,
                                         torch.tensor(negative_inf, dtype=attend_logits.dtype, device=device))
        attend = F.softmax(attend_logits, dim)
        attend = mask_attend * attend
        return attend

    def forward(self, h_V, h_E, mask_attend=None):
        n_batch, n_nodes, n_neighbors = h_E.shape[:3]
        n_heads = self.num_heads
        d = int(self.num_hidden / n_heads)
        
        Q = self.W_Q(h_V).view([n_batch, n_nodes, 1, n_heads, 1, d])
        K = self.W_K(h_E).view([n_batch, n_nodes, n_neighbors, n_heads, d, 1])
        V = self.W_V(h_E).view([n_batch, n_nodes, n_neighbors, n_heads, d])
        
        attend_logits = torch.matmul(Q, K).view([n_batch, n_nodes, n_neighbors, n_heads]).transpose(-2, -1)
        attend_logits = attend_logits / np.sqrt(d)
        
        if mask_attend is not None:
            mask = mask_attend.unsqueeze(2).expand(-1, -1, n_heads, -1)
            attend = self._masked_softmax(attend_logits, mask)
        else:
            attend = F.softmax(attend_logits, -1)
            
        h_V_update = torch.matmul(attend.unsqueeze(-2), V.transpose(2, 3))
        
        h_V_update = h_V_update.view([n_batch, n_nodes, self.num_hidden])
        h_V_update = self.W_O(h_V_update)
        return h_V_update


class TransformerLayer(nn.Module):
    def __init__(self, num_hidden, num_in, num_heads=4, dropout=0.2):
        super(TransformerLayer, self).__init__()
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.ModuleList([Normalize(num_hidden) for _ in range(2)])
        self.attention = NeighborAttention(num_hidden, num_in, num_heads)
        self.dense = PositionWiseFeedForward(num_hidden, num_hidden * 4)

    def forward(self, h_V, h_E, mask_V=None, mask_attend=None):
        # 1. Neighbor Attention
        dh = self.attention(h_V, h_E, mask_attend)
        h_V = self.norm[0](h_V + self.dropout(dh))
        
        # 2. Position-wise Feed Forward
        dh = self.dense(h_V)
        h_V = self.norm[1](h_V + self.dropout(dh))
        
        # 3. Apply Node Mask
        if mask_V is not None:
            mask_V = mask_V.unsqueeze(-1)
            h_V = mask_V * h_V
            
        return h_V


class GraphTransformer(nn.Module):
    def __init__(self, node_features, edge_features, hidden_dim, num_encoder_layers=4,
                 k_neighbors=5, augment_eps=0., dropout=0.2):
        super(GraphTransformer, self).__init__()
        self.augment_eps = augment_eps
        
        # Initial Projections
        self.W_v = nn.Linear(node_features, hidden_dim, bias=True)
        self.W_e = nn.Linear(edge_features, hidden_dim, bias=True)
        
        # Edge features are concatenated with neighbor node features (hidden_dim * 2)
        edge_input_dim = hidden_dim * 2
        
        # Transformer Layers
        self.encoder_layers = nn.ModuleList([
            TransformerLayer(hidden_dim, edge_input_dim, dropout=dropout)
            for _ in range(num_encoder_layers)
        ])
        
        # Classifier for protein-level prediction
        self.classifier = nn.Linear(hidden_dim, 1, bias=True)
        
        # Initialization
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, X, V, mask, E, E_idx):
        # V: Node features (e.g., ESM-2)
        # E: Edge features (Expected shape: [B, N, K, F_e])
        # E_idx: Neighbor indices (Expected shape: [B, N, K])
        # mask: Node mask

        if self.training and self.augment_eps > 0:
            V = V + 0.1 * self.augment_eps * torch.randn_like(V)

        h_V = self.W_v(V)
        h_E = self.W_e(E)

        # Concatenate edge features and neighbor node features
        h_EV = cat_neighbors_nodes(h_V, h_E, E_idx)

        # Create mask for attention (mask out padded/non-existent neighbors)
        mask_attend = gather_nodes(mask.unsqueeze(-1), E_idx)
        mask_attend = mask_attend.squeeze(-1)

        # Pass through transformer layers
        for layer in self.encoder_layers:
            h_V = layer(h_V, h_EV, mask_V=mask, mask_attend=mask_attend)
        
        # Protein-level readout: global average pooling (masked)
        h_protein = (h_V * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(dim=1, keepdim=True)

        # Final classification logits
        logits = self.classifier(h_protein).squeeze(-1)
        return logits


# --- 3. 数据集和加载器 (核心修改部分) ---

class ProteinDataset(Dataset):
    def __init__(self, protein_ids, esm_features_dir, edge_features_dir, edge_indices_dir, labels_dir, k_neighbors=5):
        self.protein_ids = protein_ids
        self.esm_features_dir = esm_features_dir
        self.edge_features_dir = edge_features_dir
        self.edge_indices_dir = edge_indices_dir
        self.labels_dir = labels_dir
        self.k_neighbors = k_neighbors
        self.edge_feature_dim = EDGE_FEATURE_DIM

    # [新添加的方法以修复 TypeError]
    def __len__(self):
        """返回数据集中的蛋白质数量"""
        return len(self.protein_ids)

    def _load_txt_file_to_tensor(self, path: str, is_index: bool):
        """鲁棒地加载 TXT 文件并转换为 Tensor，处理空文件情况。"""
        try:
            raw_data = np.loadtxt(path, delimiter=',')
            
            # 处理空文件的情况
            if raw_data.size == 0:
                if is_index:
                    return torch.empty(2, 0).long()
                else:
                    return torch.empty(0, self.edge_feature_dim).float()

            # 处理只有一行数据时 np.loadtxt 读出 1D 数组的情况
            if raw_data.ndim == 1:
                # 简单重塑为 (N, F) 格式
                if is_index: 
                    # 索引文件: 应该是 (E, 2)
                    raw_data = raw_data.reshape(-1, 2) 
                else: 
                    # 特征文件: 应该是 (E, 1)
                    raw_data = raw_data.reshape(-1, 1)

            data_tensor = torch.from_numpy(raw_data).float()
            
            if is_index:
                # 原始文件是 (E, 2)，PyG格式需要 (2, E)
                return data_tensor.long().T
            else:
                # 原始文件是 (E, F_e)
                return data_tensor.float()

        except Exception:
            # 文件不存在或包含无效内容时，返回空的边数组
            if is_index:
                return torch.empty(2, 0).long()
            else:
                return torch.empty(0, self.edge_feature_dim).float()

    # [核心逻辑] 将稀疏接触图转换为模型所需的固定 K 邻居格式
    def _contact_to_knn(self, features: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor):
        """将稀疏接触图转换为模型所需的固定 K 邻居格式，使用所有接触邻居，并在超过 K 时截断。"""
        num_nodes = features.size(0)
        K = self.k_neighbors
        F_e = self.edge_feature_dim

        # 初始化固定 K 邻居张量，索引用 -1 填充，特征用 0 填充
        knn_indices = torch.full((num_nodes, K), -1, dtype=torch.long)
        knn_features = torch.zeros((num_nodes, K, F_e), dtype=torch.float32)

        # 如果没有边或节点数不足，直接返回填充好的张量 (处理空接触图)
        if edge_index.size(1) == 0 or num_nodes <= 1:
            return knn_features, knn_indices

        src_nodes, dst_nodes = edge_index[0], edge_index[1]

        for i in range(num_nodes):
            # 找到节点 i 的所有邻居 (i -> j)
            is_neighbor = (src_nodes == i)
            neighbors = dst_nodes[is_neighbor] # 邻居索引 j
            attrs = edge_attr[is_neighbor]     # 对应的边特征
            
            num_neighbors = neighbors.size(0)

            if num_neighbors > 0:
                # 1. 保留所有邻居，但如果数量超过模型固定 K 限制，则进行截断
                if num_neighbors > K:
                    # 截断到 K 个 (直接保留前 K 个接触邻居)
                    neighbors = neighbors[:K]
                    attrs = attrs[:K]
                    num_neighbors = K # 更新 num_neighbors 为 K
                
                # 2. 填充至固定 K 张量
                knn_indices[i, :num_neighbors] = neighbors
                knn_features[i, :num_neighbors, :] = attrs

        return knn_features, knn_indices


    def __getitem__(self, idx):
        protein_id = self.protein_ids[idx]

        esm_path_npy = os.path.join(self.esm_features_dir, f"{protein_id}.npy")
        esm_path_pt = os.path.join(self.esm_features_dir, f"{protein_id}.pt")
        
        # 1. 加载节点特征 (ESM-2)
        if os.path.exists(esm_path_npy):
            features = torch.from_numpy(np.load(esm_path_npy)).float()
        elif os.path.exists(esm_path_pt):
            features = torch.load(esm_path_pt)
        else:
            raise FileNotFoundError(f"ESM feature file for {protein_id} not found.")

        # 2. 加载接触图 TXT 文件
        index_path = os.path.join(self.edge_indices_dir, f"{protein_id}{GRAPH_CUTOFF_SUFFIX}_index.txt")
        attr_path = os.path.join(self.edge_features_dir, f"{protein_id}{GRAPH_CUTOFF_SUFFIX}_attr.txt")

        raw_edge_index = self._load_txt_file_to_tensor(index_path, is_index=True)
        raw_edge_attr = self._load_txt_file_to_tensor(attr_path, is_index=False)
        
        # 3. 数据预处理: Squeeze 和移除 CLS/EOS 标记
        if features.dim() == 4 and features.size(0) == 1:
            features = features.squeeze(0)
        
        # ESM-2 features are [CLS, Amino_Acid_1...N, EOS], 我们移除 CLS/EOS 标记
        if features.shape[0] > 2:
            features = features[1:-1, :]
        
        # 4. 创建 Mask
        mask = torch.ones(features.shape[0], dtype=torch.float32)

        # 5. 转换为固定 K 邻居格式 (使用新的非随机逻辑)
        edge_features_knn, edge_indices_knn = self._contact_to_knn(features, raw_edge_index, raw_edge_attr)
        
        # 6. 加载标签
        label_path = os.path.join(self.labels_dir, f"{protein_id}_labels.npy")
        if os.path.exists(label_path):
             label = torch.from_numpy(np.load(label_path)).float()
             label = label.squeeze()
        else:
             raise FileNotFoundError(f"Label file for {protein_id} not found at {label_path}. Skipping.")


        return {
            'features': features,
            'edge_features': edge_features_knn,
            'edge_indices': edge_indices_knn,
            'mask': mask,
            'labels': label,
            'protein_id': protein_id  
        }


def collate_fn(batch):
    """自定义 Collate 函数，用于将批次中的序列进行 Padding。"""
    features = [item['features'] for item in batch]
    edge_features = [item['edge_features'] for item in batch] 
    edge_indices = [item['edge_indices'] for item in batch]   
    masks = [item['mask'] for item in batch]
    labels = [item['labels'] for item in batch]
    protein_ids = [item['protein_id'] for item in batch]

    # 确定批次中的最大序列长度
    max_nodes = max(f.size(0) for f in features)
    
    # K (k_neighbors) 和 Edge Feature Dim (F_e) 是固定的
    K = edge_features[0].size(1)
    edge_features_dim = edge_features[0].size(2)
    features_dim = features[0].size(1)

    # 初始化 Padding 张量
    padded_features = torch.zeros(len(features), max_nodes, features_dim)
    padded_masks = torch.zeros(len(masks), max_nodes)
    padded_labels = torch.zeros(len(labels))
    
    # 边索引使用 -1 填充
    padded_edge_features = torch.zeros(len(edge_features), max_nodes, K, edge_features_dim)
    padded_edge_indices = torch.full((len(edge_indices), max_nodes, K), -1, dtype=torch.long) 

    # 填充循环
    for i in range(len(batch)):
        f, m, e_f, e_i, l = features[i], masks[i], edge_features[i], edge_indices[i], labels[i]

        L = f.size(0)
        
        padded_features[i, :L, :] = f
        padded_masks[i, :L] = m
        padded_labels[i] = l

        # Edge features/indices 的 K 维度已经在 ProteinDataset 中固定/填充
        # 这里只需要对节点维度 (N) 进行批次填充
        padded_edge_features[i, :L, :, :] = e_f
        padded_edge_indices[i, :L, :] = e_i

    return {
        'features': padded_features,
        'masks': padded_masks,
        'edge_features': padded_edge_features,
        'edge_indices': padded_edge_indices,
        'labels': padded_labels,
        'protein_ids': protein_ids
    }


# --- 4. 训练和验证逻辑 (保持不变) ---

class GraphTransformerProcessor:
    def __init__(self, model_config, device=None):
        self.config = model_config
        self.device = self._setup_device(device)

    def _setup_device(self, device):
        if device is None:
            return torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        elif isinstance(device, str):
            if device.startswith('cuda:') and torch.cuda.is_available():
                device_id = int(device.split(':')[1])
                if device_id < torch.cuda.device_count():
                    return torch.device(device)
                else:
                    return torch.device('cuda:0')
            elif device == 'cuda' and torch.cuda.is_available():
                return torch.device('cuda:0')
        return torch.device('cpu')

    def create_model(self):
        model = GraphTransformer(**self.config)
        return model.to(self.device)

    def load_model_weights(self, model, weights_path):
        if os.path.exists(weights_path):
            state_dict = torch.load(weights_path, map_location=self.device)
            new_state_dict = {}
            for k, v in state_dict.items():
                if k.startswith('module.'):
                    new_state_dict[k[7:]] = v
                else:
                    new_state_dict[k] = v
                    
            model.load_state_dict(new_state_dict, strict=False)
            print(f"Loaded pre-trained weights from {weights_path}")
        return model

def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    total_preds, total_labels = [], []
    
    for batch_data in tqdm(loader, desc="Training"):
        optimizer.zero_grad()
        features = batch_data['features'].to(device)
        masks = batch_data['masks'].to(device)
        edge_features = batch_data['edge_features'].to(device)
        edge_indices = batch_data['edge_indices'].to(device)
        labels = batch_data['labels'].to(device)

        # X, V, mask, E, E_idx
        logits = model(None, features, masks, edge_features, edge_indices) 

        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

        preds = torch.sigmoid(logits) > 0.5
        total_preds.extend(preds.cpu().numpy())
        total_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / len(loader)
    acc = accuracy_score(total_labels, total_preds)
    
    return avg_loss, acc


def validate_epoch(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    all_scores = []
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch_data in tqdm(loader, desc="Validation"):
            features = batch_data['features'].to(device)
            masks = batch_data['masks'].to(device)
            edge_features = batch_data['edge_features'].to(device)
            edge_indices = batch_data['edge_indices'].to(device)
            labels = batch_data['labels'].to(device)

            logits = model(None, features, masks, edge_features, edge_indices)
            loss = criterion(logits, labels)
            total_loss += loss.item()

            scores = torch.sigmoid(logits)
            binary_preds = scores > 0.5
            
            all_scores.extend(scores.cpu().numpy())
            all_preds.extend(binary_preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / len(loader)

    # 计算指标
    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds)
    mcc = matthews_corrcoef(all_labels, all_preds)
    try:
        if len(np.unique(all_labels)) > 1:
            auc = roc_auc_score(all_labels, all_scores)
        else:
            auc = np.nan
    except ValueError:
        auc = np.nan

    return avg_loss, acc, f1, mcc, auc


def train_with_cv(processor, protein_ids, esm_features_dir, edge_features_dir, edge_indices_dir, labels_dir,
                  epochs, batch_size, learning_rate, output_dir, n_splits, k_neighbors):
    
    kfold = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    fold_results_list = []  
    
    global_best_mcc = -2.0 
    global_best_model_state = None

    os.makedirs(output_dir, exist_ok=True)

    for fold, (train_idx, val_idx) in enumerate(kfold.split(protein_ids)):
        print(f"\n--- Fold {fold + 1}/{n_splits} ---")
        train_protein_ids = [protein_ids[i] for i in train_idx]
        val_protein_ids = [protein_ids[i] for i in val_idx]

        train_dataset = ProteinDataset(train_protein_ids, esm_features_dir, edge_features_dir,
                                       edge_indices_dir, labels_dir, k_neighbors=k_neighbors)
        val_dataset = ProteinDataset(val_protein_ids, esm_features_dir, edge_features_dir,
                                     edge_indices_dir, labels_dir, k_neighbors=k_neighbors)

        # 错误发生在这一行，因为它需要 len(train_dataset)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

        model = processor.create_model()
        
        # 允许加载预训练权重进行微调
        if args.weights_path and os.path.exists(args.weights_path):
            model = processor.load_model_weights(model, args.weights_path)
            print("Loaded pre-trained weights for fine-tuning.")
        else:
            print("Starting training from scratch.")

        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
        criterion = nn.BCEWithLogitsLoss()
        device = processor.device

        best_fold_mcc = -2.0 

        for epoch in range(epochs):
            train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, device)
            val_loss, val_acc, val_f1, val_mcc, val_auc = validate_epoch(model, val_loader, criterion, device)
            
            val_f1_print = f"{val_f1:.4f}" if not np.isnan(val_f1) else "N/A"
            val_mcc_print = f"{val_mcc:.4f}" if not np.isnan(val_mcc) else "N/A"
            val_auc_print = f"{val_auc:.4f}" if not np.isnan(val_auc) else "N/A"
            
            print(f"Epoch {epoch + 1}/{epochs} - Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, "
                  f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}, Val F1: {val_f1_print}, Val MCC: {val_mcc_print}, Val AUC: {val_auc_print}")

            # 基于 MCC 选择最佳模型
            if not np.isnan(val_mcc) and val_mcc > best_fold_mcc:
                best_fold_mcc = val_mcc
                best_fold_metrics = {
                    'Validation Loss': val_loss,
                    'Validation Accuracy': val_acc,
                    'Validation F1-Score': val_f1,
                    'Validation MCC': val_mcc,
                    'Validation AUC': val_auc
                }
                # 更新全局最佳模型
                if val_mcc > global_best_mcc:
                    global_best_mcc = val_mcc
                    global_best_model_state = model.state_dict().copy()

        # 记录本折的最佳结果
        if best_fold_metrics:
            fold_results_list.append({
                'Fold': fold + 1,
                **best_fold_metrics
            })
            print(f"Best MCC ({best_fold_mcc:.4f}) model for fold {fold + 1} captured.")
        
        # 保存本折最佳权重
        if global_best_model_state:
             # 在这里保存该折的最佳权重
             torch.save(model.state_dict(), os.path.join(output_dir, f"last_model_fold_{fold + 1}.pth"))
            

    df_results = pd.DataFrame(fold_results_list)
    
    # 计算平均结果
    avg_results = {
        'Fold': 'Average',
        'Validation Loss': df_results['Validation Loss'].mean(),
        'Validation Accuracy': df_results['Validation Accuracy'].mean(),
        'Validation F1-Score': df_results['Validation F1-Score'].mean() if not df_results['Validation F1-Score'].empty else 'N/A',
        'Validation MCC': df_results['Validation MCC'].mean() if not df_results['Validation MCC'].empty else 'N/A',
        'Validation AUC': df_results['Validation AUC'].mean() if not df_results['Validation AUC'].empty else 'N/A'
    }
    
    # 汇总并保存到 Excel
    avg_df = pd.DataFrame([avg_results])
    df_results_final = pd.concat([df_results, avg_df], ignore_index=True)

    excel_path = os.path.join(output_dir, "training_cv_results_by_mcc.xlsx")
    df_results_final.to_excel(excel_path, index=False)

    print(f"\n--- {n_splits}-Fold CV Results ---")
    print(f"Average Validation MCC: {avg_results['Validation MCC']}")
    print(f"\n训练结果已保存到 Excel 文件: {excel_path}")

    # 保存绝对最佳模型
    final_model_path = os.path.join(output_dir, "final_best_mcc_model.pth")
    if global_best_model_state:
        torch.save(global_best_model_state, final_model_path)
        print(f"\n✅ 最终模型（基于最高 MCC: {global_best_mcc:.4f}）已保存到: {final_model_path}")
    else:
        print("\n⚠️ 警告: 无法找到一个有效且MCC分数大于-2.0的模型状态。最终模型未保存。")


# --- 5. 主函数和命令行解析 (保持不变) ---

def main():
    parser = argparse.ArgumentParser(description="Graph Transformer Training Script for Protein Prediction (5-Fold CV)")

    parser.add_argument("--node_features", type=int, default=1280, help="Node feature dimension, e.g., 1280 for ESM-2")
    parser.add_argument("--weights_path", type=str, default=None, help="Path to pre-trained model weights (optional for fine-tuning)")

    # 数据路径参数
    parser.add_argument("--esm2_features_dir", type=str, required=True,
                        help="Directory containing ESM-2 feature files (.npy or .pt)")
    parser.add_argument("--edge_features_dir", type=str, required=True,
                        help="Directory containing pre-computed edge features files (.txt)")
    parser.add_argument("--edge_indices_dir", type=str, required=True,
                        help="Directory containing pre-computed edge indices files (.txt)")
    parser.add_argument("--labels_dir", type=str, required=True,
                        help="Directory containing label files (.npy) for training")

    # 训练和输出参数
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Directory to save the trained model and CV results")
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size for training")
    parser.add_argument("--learning_rate", type=float, default=1e-4, help="Learning rate for training")
    parser.add_argument("--n_splits", type=int, default=5, help="Number of folds for K-Fold Cross-Validation")
    parser.add_argument("--k_neighbors", type=int, default=5, help="Fixed number of neighbors (K) to sample from contact graph")
    parser.add_argument("--device", type=str, default=None, help="Device to use (e.g., cuda:0, cpu)")

    global args
    args = parser.parse_args()  

    # 模型配置 (edge_features 维度固定为 1)
    config = {
        'node_features': args.node_features,
        'edge_features': EDGE_FEATURE_DIM,  
        'hidden_dim': 128,    
        'num_encoder_layers': 4,
        'k_neighbors': args.k_neighbors,    
        'dropout': 0.2
    }

    processor = GraphTransformerProcessor(config, device=args.device)

    print("\n--- 训练模式 (K-Fold 交叉验证) ---")

    try:
        # 查找所有特征文件，获取 Protein IDs
        esm_files = [f for f in os.listdir(args.esm2_features_dir) if f.endswith('.npy') or f.endswith('.pt')]
        protein_ids = [os.path.splitext(f)[0] for f in esm_files]
        if not protein_ids:
            print(f"错误: 在目录 '{args.esm2_features_dir}' 中未找到任何特征文件。")
            return
    except FileNotFoundError:
        print(f"错误: ESM-2 特征目录 '{args.esm2_features_dir}' 未找到。")
        return

    print(f"找到 {len(protein_ids)} 个蛋白质ID，开始 {args.n_splits} 折交叉验证训练...")

    train_with_cv(processor, protein_ids, args.esm2_features_dir, args.edge_features_dir,
                  args.edge_indices_dir, args.labels_dir, args.epochs, args.batch_size, 
                  args.learning_rate, args.output_dir, args.n_splits, args.k_neighbors)


if __name__ == "__main__":
    main()