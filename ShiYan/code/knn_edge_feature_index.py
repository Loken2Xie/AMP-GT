# -*- coding: utf-8 -*-
import os
import argparse
import numpy as np
from Bio.PDB import PDBParser, Selection


# ---------- 几何工具 ----------

def _safe_coord(atom):
    """Return a (3,) float ndarray, or None if coord is invalid."""
    try:
        c = atom.get_coord()
    except Exception:
        return None
    if c is None:
        return None
    c = np.asarray(c, dtype=float).ravel()
    if c.shape != (3,) or not np.isfinite(c).all():
        return None
    return c


def _dist(c1, c2):
    """Euclidean distance between two (3,) ndarrays."""
    return float(np.linalg.norm(c1 - c2))


# ---------- 图特征提取 ----------

def extract_graph_features(structure, k,
                           max_cutoff=None,
                           add_self_loops=True,
                           add_sequence_edges=True,
                           per_chain=True,
                           self_loop_weight=1.0):
    """
    Extract residue contact-graph edges from a Bio.PDB structure/model using kNN.

    Parameters
    ----------
    k : int
        Number of nearest neighbours per residue (kNN degree, before symmetrization).
    max_cutoff : float or None
        Optional distance cap (Angstrom). Only neighbours with d <= max_cutoff
        are allowed. Set to None to disable the cap entirely.
    """
    # 1) 只保留有合法 CA 坐标的残基
    residues = []
    coords = []
    for res in Selection.unfold_entities(structure, 'R'):
        if not res.has_id('CA'):
            continue
        c = _safe_coord(res['CA'])
        if c is None:
            continue
        residues.append(res)
        coords.append(c)

    n = len(residues)
    if n == 0:
        return np.empty((2, 0), dtype=np.int64), np.empty((0, 1), dtype=np.float32)

    coords = np.asarray(coords, dtype=float)        # (n, 3)
    chain_ids = [res.get_parent().id for res in residues]

    edge_indices = []
    edge_attributes = []
    added_edges = set()

    def _add(i, j, w):
        edge_indices.append([i, j])
        edge_indices.append([j, i])
        edge_attributes.append([w])
        edge_attributes.append([w])
        added_edges.add((min(i, j), max(i, j)))

    # --- 阶段一：自环 ---
    if add_self_loops:
        for i in range(n):
            edge_indices.append([i, i])
            edge_attributes.append([float(self_loop_weight)])

    # --- 阶段二：序列邻接边 i <-> i+1 ---
    if add_sequence_edges:
        for i in range(n - 1):
            if per_chain and chain_ids[i] != chain_ids[i + 1]:
                continue
            d = _dist(coords[i], coords[i + 1])
            w = 1.0 / max(d, 1e-6)
            _add(i, i + 1, w)

    # --- 阶段三：kNN 距离接触边 ---
    # 距离矩阵 (n, n)；n 通常不大（< 几千），内存可接受
    diff = coords[:, None, :] - coords[None, :, :]      # (n, n, 3)
    dist_mat = np.linalg.norm(diff, axis=-1)             # (n, n)
    np.fill_diagonal(dist_mat, np.inf)                    # 排除自身

    # per_chain: 跨链距离置为 inf，使其不被选为 kNN 邻居
    if per_chain:
        for i in range(n):
            for j in range(n):
                if i != j and chain_ids[i] != chain_ids[j]:
                    dist_mat[i, j] = np.inf

    # 对每个 i 取最近的 k 个邻居
    # 使用 argpartition 而非 argsort，O(n^2 log k) 级别，更高效
    k_eff = min(k, n - 1)
    if k_eff <= 0:
        if not edge_indices:
            return (np.empty((2, 0), dtype=np.int64),
                    np.empty((0, 1), dtype=np.float32))
    else:
        # 每一行的最近 k 个邻居的索引（未排序）
        knn_idx = np.argpartition(dist_mat, kth=k_eff - 1, axis=1)[:, :k_eff]

        for i in range(n):
            for j in knn_idx[i]:
                j = int(j)
                d = dist_mat[i, j]
                # 若该邻居已被 per_chain 屏蔽为 inf，直接跳过
                if not np.isfinite(d):
                    continue
                # 可选的 max_cutoff 上限
                if max_cutoff is not None and d > max_cutoff:
                    continue
                key = (min(i, j), max(i, j))
                if key in added_edges:
                    continue
                w = 1.0 / max(d, 1e-6)
                _add(i, j, w)

    if not edge_indices:
        return np.empty((2, 0), dtype=np.int64), np.empty((0, 1), dtype=np.float32)

    edge_index = np.asarray(edge_indices, dtype=np.int64).T      # (2, E)
    edge_attr = np.asarray(edge_attributes, dtype=np.float32)    # (E, 1)
    return edge_index, edge_attr


# ---------- 批量处理 ----------

def process_all_pdbs(pdb_dir, output_dir, k,
                     max_cutoff=None,
                     add_self_loops=True,
                     add_sequence_edges=True,
                     per_chain=True,
                     suffix=None):
    os.makedirs(output_dir, exist_ok=True)
    parser = PDBParser(QUIET=True)
    if suffix is not None:
        tag = suffix
    elif max_cutoff is not None:
        tag = f"knn{k}_{max_cutoff:g}A"
    else:
        tag = f"knn{k}"

    print(f"Processing PDB files in {pdb_dir} "
          f"(k={k}, max_cutoff={max_cutoff}, self_loops={add_self_loops}, "
          f"seq_edges={add_sequence_edges}, per_chain={per_chain})...")

    n_ok = n_skip = n_err = 0

    for filename in sorted(os.listdir(pdb_dir)):
        if not filename.endswith(".pdb"):
            continue
        pdb_path = os.path.join(pdb_dir, filename)
        base_name = os.path.splitext(filename)[0]
        idx_path = os.path.join(output_dir, f"{base_name}_{tag}_index.txt")
        attr_path = os.path.join(output_dir, f"{base_name}_{tag}_attr.txt")

        print(f"-> Processing: {filename}")
        try:
            structure = parser.get_structure(base_name, pdb_path)
            model = structure[0]
            edge_index, edge_attr = extract_graph_features(
                model, k,
                max_cutoff=max_cutoff,
                add_self_loops=add_self_loops,
                add_sequence_edges=add_sequence_edges,
                per_chain=per_chain,
            )
            if edge_index.shape[1] == 0:
                print(f"   [WARN] {filename}: no valid residues/edges, skipped.")
                n_skip += 1
                continue

            np.savetxt(idx_path, edge_index.T, fmt='%d', delimiter=',')
            np.savetxt(attr_path, edge_attr, fmt='%.6f', delimiter=',')

            print(f"   [OK] directed edges: {edge_index.shape[1]}")
            n_ok += 1
        except Exception as e:
            print(f"   [ERROR] {filename}: {type(e).__name__}: {e}")
            n_err += 1

    print(f"Done. OK={n_ok}, skipped={n_skip}, errors={n_err}")


# ---------- CLI ----------

def build_argparser():
    p = argparse.ArgumentParser(
        description="Extract residue contact-graph edges via kNN (ESMFold-safe).")
    p.add_argument("-i", "--pdb-dir", required=True)
    p.add_argument("-o", "--output-dir", required=True)
    p.add_argument("-k", "--k", type=int, default=10,
                   help="Number of nearest neighbours per residue (default: 10).")
    p.add_argument("--max-cutoff", type=float, default=None,
                   help="Optional distance cap in Angstrom (default: None, no cap).")
    p.add_argument("--no-self-loops", action="store_true",
                   help="Disable self-loops (default: enabled).")
    p.add_argument("--no-seq-edges", action="store_true",
                   help="Disable forced i<->i+1 edges (default: enabled).")
    p.add_argument("--allow-inter-chain", action="store_true",
                   help="Allow edges between chains (default: intra-chain only).")
    p.add_argument("--suffix", type=str, default=None)
    return p


def main():
    args = build_argparser().parse_args()
    process_all_pdbs(
        pdb_dir=args.pdb_dir,
        output_dir=args.output_dir,
        k=args.k,
        max_cutoff=args.max_cutoff,
        add_self_loops=not args.no_self_loops,
        add_sequence_edges=not args.no_seq_edges,
        per_chain=not args.allow_inter_chain,
        suffix=args.suffix,
    )


if __name__ == "__main__":
    main()