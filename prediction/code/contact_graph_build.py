# -*- coding: utf-8 -*-
import os
import numpy as np
import torch
from Bio.PDB import PDBParser, Selection

# --- 配置参数 ---
# 1. 存放 PDB 文件的文件夹路径
PDB_DIR = "prediction_data/esmfold_output/"
# 2. 边特征和索引的保存路径
OUTPUT_DIR = "prediction_data/contact_graph_feature/"
# 3. 接触截止距离 (Å)。
CONTACT_CUTOFF = 10.0  


def extract_graph_features_enhanced(structure, cutoff: float):
    """
    从 PDB 结构中提取图的边索引和边特征。
    已包含：自环、双向序列邻接边和双向接触边。
    """
    
    # 提取所有残基，仅保留有 Cα 的残基
    residues = [
        res for res in Selection.unfold_entities(structure, 'R')
        if res.has_id('CA') 
    ]

    num_residues = len(residues)
    
    # 1. 残基数量不足 2：返回空数组
    if num_residues < 2:
        return np.empty((2, 0), dtype=np.long), np.empty((0, 1), dtype=np.float32)

    ca_atoms = [res['CA'] for res in residues]

    # 存储边的索引和特征
    edge_indices = []
    edge_attributes = []
    
    # 用于防止重复添加边的集合 (i, j)，主要用于跳过序列邻接边
    added_edges = set() 

    # --- 阶段一：添加自环 (Self-loops) ---
    for i in range(num_residues):
        # 添加 i -> i (自环)
        edge_indices.append([i, i])
        # 自环的边特征值通常设为 1.0 (代表 1/d, 简化处理)
        edge_attributes.append([1.0])

    # --- 阶段二：强制添加序列邻接边 (i <-> i+1) ---
    for i in range(num_residues - 1):
        j = i + 1
        
        # 计算 Cα 原子之间的欧式距离
        distance = ca_atoms[i] - ca_atoms[j] 
        attr_value = 1.0 / distance
        
        # 添加 i -> j 和 j -> i (双向)
        edge_indices.append([i, j])
        edge_indices.append([j, i])
        edge_attributes.append([attr_value])
        edge_attributes.append([attr_value])
        
        # 标记已添加
        added_edges.add((i, j))


    # --- 阶段三：添加基于距离的接触边 (距离 <= cutoff) ---
    for i in range(num_residues):
        for j in range(i + 1, num_residues):
            # 跳过已作为序列邻接边添加的边
            if (i, j) in added_edges:
                continue
                
            distance = ca_atoms[i] - ca_atoms[j]

            # 只有距离小于截止距离的残基对才建立边
            if distance <= cutoff:
                attr_value = 1.0 / distance
                
                # 1. 存储索引 (双向连接)
                edge_indices.append([i, j])
                edge_indices.append([j, i])

                # 2. 存储边特征：使用距离的倒数 1/d 
                edge_attributes.append([attr_value])
                edge_attributes.append([attr_value])
                
    
    edge_index = np.array(edge_indices).T # 转换为 PyG 惯用的 (2, E) 形状
    edge_attr = np.array(edge_attributes, dtype=np.float32)

    return edge_index, edge_attr


def process_all_pdbs(pdb_dir: str, output_dir: str, cutoff: float):
    """
    批量处理文件夹中的 PDB 文件并保存图特征。
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"创建输出文件夹: {output_dir}")

    parser = PDBParser(QUIET=True)

    print(f"开始处理 {pdb_dir} 文件夹中的 PDB 文件 (接触截止距离: {cutoff}Å)...")

    for filename in os.listdir(pdb_dir):
        if filename.endswith(".pdb"):
            pdb_path = os.path.join(pdb_dir, filename)
            base_name = os.path.splitext(filename)[0]

            # 定义输出文件名
            idx_path = os.path.join(output_dir, f"{base_name}_enhanced_{int(cutoff)}A_index.txt")
            attr_path = os.path.join(output_dir, f"{base_name}_enhanced_{int(cutoff)}A_attr.txt")

            print(f"-> 正在处理文件: {filename}")

            try:
                structure = parser.get_structure(base_name, pdb_path)
                model = structure[0]

                # 提取图特征 (使用增强版函数)
                edge_index, edge_attr = extract_graph_features_enhanced(model, cutoff)

                # 检查是否是 N=0 或 N=1 的情况
                is_empty_graph = edge_index.shape[1] == 0
                if is_empty_graph:
                    # 再次获取残基数量进行精确判断
                    residues = [res for res in Selection.unfold_entities(model, 'R') if res.has_id('CA')]
                    num_residues = len(residues)
                    
                    if num_residues == 0:
                        print(f"    [警告] {filename} (N=0) 无有效残基，生成空图文件。")
                    elif num_residues == 1:
                        # 对于 N=1 的情况，只会有自环边 (E=1)
                        print(f"    [警告] {filename} (N=1) 残基数不足以构建接触边，仅保留自环。")
                else:
                    # 打印边的数量 (注意：这里是双向边 + 自环的总数)
                    print(f"    [成功] 总边数量: {edge_index.shape[1]}")

                # 保存边索引 (即使为空也保存)
                np.savetxt(idx_path, edge_index.T, fmt='%d', delimiter=',') # 保存时转回 (E, 2) 格式
                # 保存边特征 (即使为空也保存)
                np.savetxt(attr_path, edge_attr, fmt='%.6f', delimiter=',')
                
                print(f"    [保存] 边文件已生成到: {output_dir}")

            except Exception as e:
                print(f"    [错误] 处理 {filename} 时发生错误: {e}")

    print("所有 PDB 文件处理完成。")


# --- 运行主函数 ---
if __name__ == "__main__":
    process_all_pdbs(PDB_DIR, OUTPUT_DIR, CONTACT_CUTOFF)