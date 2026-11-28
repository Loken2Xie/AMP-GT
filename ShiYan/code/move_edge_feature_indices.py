# -*- coding: utf-8 -*-
import os
import shutil
import argparse
from pathlib import Path
import sys


def classify_and_move_files(source_dir: str,
                            edge_feature_dir: str,
                            edge_indices_dir: str,
                            dist_dir: str = None,
                            dist_suffix: str = "_dist.txt",
                            handle_dist: bool = True):
    """
    遍历源目录，按后缀分类移动 .txt 文件：
      - '*_attr.txt'  -> edge_feature_dir
      - '*index.txt'  -> edge_indices_dir
      - '*_dist.txt'  -> dist_dir（仅当 dist_dir 不为 None 且 handle_dist=True）
    其余 .txt 跳过并计数。

    Args:
        source_dir (str): 源目录路径。
        edge_feature_dir (str): 存放边特征文件的目标目录路径。
        edge_indices_dir (str): 存放边索引文件的目标目录路径。
        dist_dir (str | None): 存放距离矩阵文件的目标目录；None 表示不处理 dist。
        dist_suffix (str): 距离矩阵文件的匹配后缀，默认 '_dist.txt'。
        handle_dist (bool): 是否处理 dist 文件（False 则跳过，兼容旧行为）。
    """

    source_path_obj = Path(source_dir)
    if not source_path_obj.is_dir():
        print(f"❌ 错误：源目录 '{source_dir}' 不存在或不是一个有效目录。")
        sys.exit(1)

    Path(edge_feature_dir).mkdir(parents=True, exist_ok=True)
    Path(edge_indices_dir).mkdir(parents=True, exist_ok=True)

    do_dist = handle_dist and (dist_dir is not None)
    if do_dist:
        Path(dist_dir).mkdir(parents=True, exist_ok=True)

    print(f"源目录: {source_dir}")
    print(f"目标目录 (特征): {edge_feature_dir}")
    print(f"目标目录 (索引): {edge_indices_dir}")
    if do_dist:
        print(f"目标目录 (距离): {dist_dir}  (suffix='{dist_suffix}')")
    else:
        print("目标目录 (距离): 未启用（dist 文件将被跳过）")
    print("-" * 40)

    moved_count = 0
    skipped_count = 0

    for filename in os.listdir(source_dir):
        if not filename.endswith('.txt'):
            continue

        source_path = os.path.join(source_dir, filename)

        if filename.endswith('_attr.txt'):
            destination_path = os.path.join(edge_feature_dir, filename)
            shutil.move(source_path, destination_path)
            print(f"已移动 (特征): {filename}")
            moved_count += 1
        elif filename.endswith('index.txt'):
            destination_path = os.path.join(edge_indices_dir, filename)
            shutil.move(source_path, destination_path)
            print(f"已移动 (索引): {filename}")
            moved_count += 1
        elif do_dist and filename.endswith(dist_suffix):
            destination_path = os.path.join(dist_dir, filename)
            shutil.move(source_path, destination_path)
            print(f"已移动 (距离): {filename}")
            moved_count += 1
        else:
            print(f"跳过未知类型 .txt 文件: {filename}")
            skipped_count += 1

    print("-" * 40)
    print(f"✅ 所有文件移动完成。")
    print(f"总计移动文件数: {moved_count}")
    print(f"总计跳过文件数 (未知类型 .txt): {skipped_count}")


def build_argparser():
    parser = argparse.ArgumentParser(
        description="按文件名后缀将 .txt 文件分类移动到边特征 / 边索引 / 距离矩阵目录。"
    )
    parser.add_argument(
        "-s", "--source-dir", required=True,
        help="源目录路径（包含 *_attr.txt / *index.txt / *_dist.txt 的目录）。"
    )
    parser.add_argument(
        "-f", "--edge-feature-dir", required=True,
        help="边特征文件（*_attr.txt）的目标目录路径。"
    )
    parser.add_argument(
        "-i", "--edge-indices-dir", required=True,
        help="边索引文件（*index.txt）的目标目录路径。"
    )
    parser.add_argument(
        "-d", "--dist-dir", type=str, default=None,
        help="距离矩阵文件（*_dist.txt）的目标目录路径。"
             "不传则跳过 dist 文件（兼容旧行为）。"
    )
    parser.add_argument(
        "--dist-suffix", type=str, default="_dist.txt",
        help="距离矩阵文件的匹配后缀，默认 '_dist.txt'。"
    )
    parser.add_argument(
        "--no-dist", action="store_true",
        help="显式关闭 dist 文件的处理（即使传了 -d 也跳过）。"
    )
    return parser


if __name__ == "__main__":
    args = build_argparser().parse_args()
    classify_and_move_files(
        args.source_dir,
        args.edge_feature_dir,
        args.edge_indices_dir,
        dist_dir=args.dist_dir,
        dist_suffix=args.dist_suffix,
        handle_dist=not args.no_dist,
    )