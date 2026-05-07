# -*- coding: utf-8 -*-
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import argparse
import os
import sys
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from pathlib import Path


# ====================================================================
# [常量配置] 必须与训练代码中保持一致！
# 接触图文件后缀和边特征维度
GRAPH_CUTOFF_SUFFIX = "_enhanced_8A"
EDGE_FEATURE_DIM = 1
# ====================================================================

# --- 1. Transformer 核心组件定义 (与训练代码完全相同) ---

# 注意：为了简洁，这里省略了 Normalize, PositionWiseFeedForward, NeighborAttention, TransformerLayer 的代码
# 请确保将训练代码 (GTransformer.py) 中定义的所有这些类，以及辅助函数
# gather_nodes 和 cat_neighbors_nodes 完整复制到这个预测脚本中，以保证模型结构一致性。

# === 请将以下模块从 GTransformer.py 完整复制过来 ===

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
        # E: Edge features 
        # E_idx: Neighbor indices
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

# === 复制结束 ===


# --- 2. 预测数据集和加载器 (基于训练代码简化和调整) ---

class PredictionDataset(Dataset):
    def __init__(self, protein_ids, esm_features_dir, edge_features_dir, edge_indices_dir, k_neighbors=5):
        self.protein_ids = protein_ids
        self.esm_features_dir = esm_features_dir
        self.edge_features_dir = edge_features_dir
        self.edge_indices_dir = edge_indices_dir
        self.k_neighbors = k_neighbors
        self.edge_feature_dim = EDGE_FEATURE_DIM

    def __len__(self):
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

            if raw_data.ndim == 1:
                if is_index: 
                    # raw_data = raw_data.reshape(-1, 2) # 【注意】np.loadtxt对于单行单列数据可能返回0维，这里应该更鲁棒地处理
                    # 假定单行或单列数据都是边对或边特征
                    if is_index:
                         raw_data = raw_data.reshape(1, 2) if raw_data.size == 2 else raw_data.reshape(-1, 2)
                    else:
                         raw_data = raw_data.reshape(1, 1) if raw_data.size == 1 else raw_data.reshape(-1, 1)
                else: 
                    raw_data = raw_data.reshape(-1, 1)

            data_tensor = torch.from_numpy(raw_data).float()
            
            if is_index:
                # 原始文件是 (E, 2)，PyG格式需要 (2, E)
                # 确保是二维张量才能转置
                if data_tensor.dim() == 2:
                    return data_tensor.long().T
                else:
                    # 如果维度不对，假设它是一个空图或单行数据，返回空
                    return torch.empty(2, 0).long()
            else:
                return data_tensor.float()

        except Exception:
            # 文件不存在或包含无效内容时，返回空的边数组
            if is_index:
                return torch.empty(2, 0).long()
            else:
                return torch.empty(0, self.edge_feature_dim).float()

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
                if num_neighbors > K:
                    neighbors = neighbors[:K]
                    attrs = attrs[:K]
                    num_neighbors = K 
                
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
        
        if features.shape[0] > 2:
            features = features[1:-1, :]
        
        num_nodes = features.shape[0] # 获取残基数量
        
        # *** 关键点：这里我们假设 raw_edge_index/attr 已经包含双向边和自环 (方案一已完成) ***
        
        # 4. 创建 Mask
        mask = torch.ones(num_nodes, dtype=torch.float32)

        # 5. 转换为固定 K 邻居格式
        edge_features_knn, edge_indices_knn = self._contact_to_knn(
            features, raw_edge_index, raw_edge_attr
        )
        
        # ## 【新增/修改】: 根据文件名推断真实标签 (True Label)
        # 规则：不包含 "non" 字段为 1 (阳性)，包含 "non" 字段为 0 (阴性)
        true_label = 1.0 
        if "non" in protein_id:
             true_label = 0.0

        # Note: labels 字段在这里用于 collate_fn 的占位符，但实际用于 true_label
        return {
            'features': features,
            'edge_features': edge_features_knn,
            'edge_indices': edge_indices_knn,
            'mask': mask,
            'true_label': torch.tensor(true_label).float().squeeze(), ## 【新增/修改】: 返回 true_label
            'protein_id': protein_id  
        }


def collate_fn_predict(batch):
    """自定义 Collate 函数，用于将批次中的序列进行 Padding。"""
    features = [item['features'] for item in batch]
    edge_features = [item['edge_features'] for item in batch] 
    edge_indices = [item['edge_indices'] for item in batch]   
    masks = [item['mask'] for item in batch]
    true_labels = [item['true_label'] for item in batch] ## 【修改】: 收集 true_label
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
    padded_true_labels = torch.zeros(len(true_labels)) ## 【修改】: 初始化 padded_true_labels
    
    padded_edge_features = torch.zeros(len(edge_features), max_nodes, K, edge_features_dim)
    padded_edge_indices = torch.full((len(edge_indices), max_nodes, K), -1, dtype=torch.long) 

    # 填充循环
    for i in range(len(batch)):
        f, m, e_f, e_i, l = features[i], masks[i], edge_features[i], edge_indices[i], true_labels[i] ## 【修改】: 使用 true_labels
        L = f.size(0)
        
        padded_features[i, :L, :] = f
        padded_masks[i, :L] = m
        padded_true_labels[i] = l ## 【修改】: 填充 padded_true_labels

        padded_edge_features[i, :L, :, :] = e_f
        padded_edge_indices[i, :L, :] = e_i

    return {
        'features': padded_features,
        'masks': padded_masks,
        'edge_features': padded_edge_features,
        'edge_indices': padded_edge_indices,
        'true_labels': padded_true_labels, ## 【修改】: 返回 true_labels
        'protein_ids': protein_ids
    }

# --- 3. 推理逻辑 ---

def inference_with_model(model: GraphTransformer, loader: DataLoader, device: torch.device):
    model.eval()
    inference_results = []
    
    with torch.no_grad():
        for batch_data in tqdm(loader, desc="Predicting"):
            features = batch_data['features'].to(device)
            masks = batch_data['masks'].to(device)
            edge_features = batch_data['edge_features'].to(device)
            edge_indices = batch_data['edge_indices'].to(device)
            protein_ids = batch_data['protein_ids']
            true_labels = batch_data['true_labels'].cpu().numpy() ## 【新增】: 收集真实标签
            

            # X, V, mask, E, E_idx
            logits = model(None, features, masks, edge_features, edge_indices)
            scores = torch.sigmoid(logits).cpu().numpy()
            
            for i in range(len(protein_ids)):
                prediction_score = scores[i].item()
                prediction_results = 1 if prediction_score > 0.5 else 0
                true_label = true_labels[i].item() ## 【新增】: 获取单个真实标签
                
                inference_results.append({
                    'Entry': protein_ids[i],
                    'Prediction_Score': prediction_score,
                    'prediction_results': prediction_results,
                    'true_label': true_label, ## 【新增】: 添加 True_Label
                })
                
    return inference_results


# --- 4. 主函数 ---

def main():
    parser = argparse.ArgumentParser(description="Graph Transformer Prediction Script")

    parser.add_argument("--model_weights_path", type=str, required=True, help="Path to the trained model weights (.pth file, e.g., final_best_mcc_model.pth)")
    parser.add_argument("--esm2_features_dir", type=str, required=True, help="Directory containing ESM-2 feature files (.npy or .pt) for prediction")
    parser.add_argument("--edge_features_dir", type=str, required=True, help="Directory containing pre-computed edge features files (.txt) for prediction")
    parser.add_argument("--edge_indices_dir", type=str, required=True, help="Directory containing pre-computed edge indices files (.txt) for prediction")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save the prediction results (Excel file)")
    
    # 模型和数据参数 (必须与训练时保持一致)
    parser.add_argument("--node_features", type=int, default=1280, help="Node feature dimension (ESM-2 default)")
    parser.add_argument("--hidden_dim", type=int, default=128, help="Hidden dimension of the model")
    parser.add_argument("--num_encoder_layers", type=int, default=4, help="Number of encoder layers")
    parser.add_argument("--k_neighbors", type=int, default=5, help="Fixed number of neighbors (K) used during training")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size for prediction")
    parser.add_argument("--device", type=str, default=None, help="Device to use (e.g., cuda:0, cpu)")

    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)

    # 确定设备
    if args.device is None:
        device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)

    # 1. 初始化模型配置
    config = {
        'node_features': args.node_features,
        'edge_features': EDGE_FEATURE_DIM,  
        'hidden_dim': args.hidden_dim,    
        'num_encoder_layers': args.num_encoder_layers,
        'k_neighbors': args.k_neighbors,    
        'dropout': 0.0 # 推理时关闭 dropout
    }
    model = GraphTransformer(**config).to(device)

    # 2. 加载模型权重
    if not os.path.exists(args.model_weights_path):
        print(f"错误: 找不到模型权重文件: {args.model_weights_path}")
        return

    try:
        state_dict = torch.load(args.model_weights_path, map_location=device)
        # 兼容 DataParallel 或保存时的 module. 前缀
        new_state_dict = {}
        for k, v in state_dict.items():
            if k.startswith('module.'):
                new_state_dict[k[7:]] = v
            else:
                new_state_dict[k] = v
                
        model.load_state_dict(new_state_dict, strict=True)
        print(f"✅ 成功加载模型权重: {args.model_weights_path}")
    except Exception as e:
        print(f"错误: 加载模型权重失败。请检查模型结构和权重文件是否匹配。错误: {e}")
        return

    # 3. 准备数据集
    try:
        # 只查找特征文件，因为特征文件是唯一的
        esm_files = [f for f in os.listdir(args.esm2_features_dir) if f.endswith('.npy') or f.endswith('.pt')]
        protein_ids = [os.path.splitext(f)[0] for f in esm_files]
        if not protein_ids:
            print(f"错误: 在目录 '{args.esm2_features_dir}' 中未找到任何特征文件。")
            return
    except FileNotFoundError:
        print(f"错误: ESM-2 特征目录 '{args.esm2_features_dir}' 未找到。")
        return

    print(f"找到 {len(protein_ids)} 个蛋白质ID，开始预测...")
    
    # 4. 创建 DataLoader
    predict_dataset = PredictionDataset(protein_ids, 
                                        args.esm2_features_dir, 
                                        args.edge_features_dir, 
                                        args.edge_indices_dir, 
                                        k_neighbors=args.k_neighbors)
                                        
    predict_loader = DataLoader(predict_dataset, 
                                batch_size=args.batch_size, 
                                shuffle=False, 
                                collate_fn=collate_fn_predict)

    # 5. 执行推理
    inference_results = inference_with_model(model, predict_loader, device)

    # 6. 保存结果
    if inference_results:
        df_inference = pd.DataFrame(inference_results)
        # 确保 True_Label 列是整数类型
        df_inference['true_label'] = df_inference['true_label'].astype(int) 
        excel_path = os.path.join(args.output_dir, "prediction_results.xlsx")
        df_inference.to_excel(excel_path, index=False)
        print(f"\n✅ 所有蛋白质预测完毕。结果已保存到 Excel 文件: {excel_path}")
    else:
        print("\n警告: 未能处理任何蛋白质，未生成 Excel 结果文件。")


if __name__ == "__main__":
    main()