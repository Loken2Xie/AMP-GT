# -*- coding: utf-8 -*-
"""
构图脚本（ESM2 序列对齐版）

设计原则：
  1. 图的节点数 = ESM2 序列长度 L（由 --esm2_dir 里同名 .npy 的第一维决定）
  2. PDB 残基通过 res.id[1] 映射到序列位置（0-based），能对上且 CA 有效的填真实坐标
  3. 对不上的位置（缺残基、缺 CA、坐标 nan/inf）填 nan，dist=inf，不连边
  4. 输出：*_index.txt (2,E)、*_attr.txt (E,1)、*_dist.txt (L,L)
"""
import os
import argparse
import numpy as np
from Bio.PDB import PDBParser, Selection


def _safe_ca_coord(res):
    """Return (3,) float32 coord or None."""
    if not res.has_id('CA'):
        return None
    try:
        c = res['CA'].coord
    except Exception:
        return None
    if c is None:
        return None
    c = np.asarray(c, dtype=np.float32).ravel()
    if c.shape != (3,) or not np.isfinite(c).all():
        return None
    return c


def _get_seq_length(esm2_dir, base_name):
    """Read ESM2 feature length L. Returns None if not found."""
    p = os.path.join(esm2_dir, f"{base_name}.npy")
    if not os.path.exists(p):
        return None
    x = np.load(p, mmap_mode='r')
    if x.ndim == 1:
        return 1
    return int(x.shape[0])


def extract_graph_features(pdb_path, esm2_dir, cutoff,
                           add_sequence_edges=False, per_chain=True,
                           base_name=None):
    """
    Returns
    -------
    edge_index : (2, E) int64
    edge_attr  : (E, 1) float32
    dist_matrix: (L, L) float32  (inf where coords unavailable)
    L          : int
    """
    if base_name is None:
        base_name = os.path.splitext(os.path.basename(pdb_path))[0]

    L = _get_seq_length(esm2_dir, base_name)
    if L is None or L < 2:
        return None, None, None, L

    parser = PDBParser(QUIET=True)
    structure = parser.get_structure(base_name, pdb_path)
    model = structure[0]

    residues = list(Selection.unfold_entities(model, 'R'))

    # Map residue -> sequence index (0-based). Prefer res.id[1]-1 if it fits;
    # otherwise fall back to sequential order.
    coords = np.full((L, 3), np.nan, dtype=np.float32)
    chain_ids = [None] * L

    # heuristic: if all resseq are 1..L exactly, use them directly
    resseqs = [r.id[1] for r in residues]
    use_resseq = (
        len(resseqs) == L
        and min(resseqs) == 1
        and max(resseqs) == L
        and len(set(resseqs)) == L
    )

    if use_resseq:
        seq_idx_map = {id(r): r.id[1] - 1 for r in residues}
    else:
        # fallback: sequential order, but skip if counts mismatch
        seq_idx_map = {id(r): i for i, r in enumerate(residues)}

    for r in residues:
        i = seq_idx_map[id(r)]
        if i < 0 or i >= L:
            continue
        c = _safe_ca_coord(r)
        if c is not None:
            coords[i] = c
        chain_ids[i] = r.get_parent().id

    # Pairwise distance matrix; nan -> inf
    diff = coords[:, None, :] - coords[None, :, :]
    with np.errstate(invalid='ignore'):
        dist = np.sqrt((diff ** 2).sum(-1)).astype(np.float32)
    dist = np.where(np.isfinite(dist), dist, np.inf)
    np.fill_diagonal(dist, 0.0)

    edge_indices = []
    edge_attributes = []
    added_edges = set()

    def _add_edge(i, j, d):
        w = 1.0 / max(float(d), 1e-6)
        edge_indices.append([i, j])
        edge_indices.append([j, i])
        edge_attributes.append([w])
        edge_attributes.append([w])
        added_edges.add((min(i, j), max(i, j)))

    if add_sequence_edges:
        for i in range(L - 1):
            j = i + 1
            if per_chain and chain_ids[i] != chain_ids[j]:
                continue
            d = dist[i, j]
            if np.isfinite(d):
                _add_edge(i, j, d)

    for i in range(L):
        for j in range(i + 1, L):
            if (i, j) in added_edges:
                continue
            if per_chain and chain_ids[i] != chain_ids[j]:
                continue
            d = dist[i, j]
            if np.isfinite(d) and d <= cutoff:
                _add_edge(i, j, d)

    edge_index = (np.array(edge_indices, dtype=np.int64).T
                  if edge_indices else np.empty((2, 0), dtype=np.int64))
    edge_attr = (np.array(edge_attributes, dtype=np.float32)
                 if edge_attributes else np.empty((0, 1), dtype=np.float32))
    return edge_index, edge_attr, dist, L


def process_all_pdbs(pdb_dir, esm2_dir, output_dir, cutoff,
                     add_sequence_edges=False, suffix=None,
                     per_chain=True, dist_inf_value=999.0):
    os.makedirs(output_dir, exist_ok=True)
    tag = suffix if suffix is not None else f"{cutoff:g}A"

    print(f"PDB dir : {pdb_dir}")
    print(f"ESM2 dir: {esm2_dir}")
    print(f"Out dir : {output_dir}")
    print(f"cutoff={cutoff}A, sequence_edges={add_sequence_edges}, "
          f"per_chain={per_chain}, tag='{tag}'")
    print("-" * 60)

    n_ok = n_skip = n_err = 0

    for filename in sorted(os.listdir(pdb_dir)):
        if not filename.endswith(".pdb"):
            continue
        pdb_path = os.path.join(pdb_dir, filename)
        base_name = os.path.splitext(filename)[0]

        idx_path = os.path.join(output_dir, f"{base_name}_{tag}_index.txt")
        attr_path = os.path.join(output_dir, f"{base_name}_{tag}_attr.txt")
        dist_path = os.path.join(output_dir, f"{base_name}_{tag}_dist.txt")

        print(f"-> {filename}")
        try:
            edge_index, edge_attr, dist_matrix, L = extract_graph_features(
                pdb_path, esm2_dir, cutoff,
                add_sequence_edges=add_sequence_edges,
                per_chain=per_chain,
                base_name=base_name,
            )
            if L is None or L < 2:
                print(f"   [SKIP] ESM2 feature not found or L<2 (L={L}).")
                n_skip += 1
                continue
            if dist_matrix is None:
                print(f"   [SKIP] failed to build dist matrix.")
                n_skip += 1
                continue

            # replace inf with dist_inf_value for text storage
            dist_save = np.where(np.isinf(dist_matrix), dist_inf_value, dist_matrix)
            np.savetxt(dist_path, dist_save, fmt='%.6f', delimiter=',')

            np.savetxt(idx_path, edge_index, fmt='%d', delimiter=',')
            np.savetxt(attr_path, edge_attr, fmt='%.6f', delimiter=',')

            n_valid = int(np.isfinite(dist_matrix).sum(0).astype(bool).sum())
            print(f"   [OK] L={L}, valid_coords={n_valid}, "
                  f"directed_edges={edge_index.shape[1]}")
            n_ok += 1
        except Exception as e:
            print(f"   [ERROR] {type(e).__name__}: {e}")
            n_err += 1

    print("-" * 60)
    print(f"Done. OK={n_ok}, skipped={n_skip}, errors={n_err}")


def build_argparser():
    p = argparse.ArgumentParser(
        description="Build contact-graph features aligned to ESM2 sequence length."
    )
    p.add_argument("-i", "--pdb-dir", required=True,
                   help="Directory containing input .pdb files.")
    p.add_argument("-e", "--esm2-dir", required=True,
                   help="Directory containing ESM2 .npy files (same base names as PDBs). "
                        "Used to determine sequence length L.")
    p.add_argument("-o", "--output-dir", required=True,
                   help="Directory to save index/attr/dist files.")
    p.add_argument("-c", "--cutoff", type=float, default=15.0,
                   help="Contact cutoff in Angstrom. Default: 15.0")
    p.add_argument("--add-sequence-edges", action="store_true",
                   help="Also add i<->i+1 edges (only if both have valid coords).")
    p.add_argument("--suffix", type=str, default=None,
                   help="Filename suffix tag. Default: '<cutoff>A'.")
    p.add_argument("--allow-inter-chain", action="store_true",
                   help="Allow edges between different chains.")
    p.add_argument("--dist-inf-value", type=float, default=999.0,
                   help="Value written to dist file where distance is undefined.")
    return p


def main():
    args = build_argparser().parse_args()
    process_all_pdbs(
        pdb_dir=args.pdb_dir,
        esm2_dir=args.esm2_dir,
        output_dir=args.output_dir,
        cutoff=args.cutoff,
        add_sequence_edges=args.add_sequence_edges,
        suffix=args.suffix,
        per_chain=not args.allow_inter_chain,
        dist_inf_value=args.dist_inf_value,
    )


if __name__ == "__main__":
    main()