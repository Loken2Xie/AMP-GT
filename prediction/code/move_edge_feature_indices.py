import os
import shutil
from pathlib import Path
import sys


def classify_and_move_files(source_dir: str, edge_feature_dir: str, edge_indices_dir: str):
    """
    遍历源目录，将以 '_edge_features.pt' 结尾的文件移动到 edge_feature_dir，
    将以 '_edge_indices.pt' 结尾的文件移动到 edge_indices_dir。

    Args:
        source_dir (str): 源目录路径。
        edge_feature_dir (str): 存放边特征文件的目标目录路径。
        edge_indices_dir (str): 存放边索引文件的目标目录路径。
    """

    # 检查源目录是否存在
    source_path_obj = Path(source_dir)
    if not source_path_obj.is_dir():
        print(f"❌ 错误：源目录 '{source_dir}' 不存在或不是一个有效目录。")
        sys.exit(1)

    # 确保目标目录存在，如果不存在则创建
    Path(edge_feature_dir).mkdir(parents=True, exist_ok=True)
    Path(edge_indices_dir).mkdir(parents=True, exist_ok=True)

    print(f"源目录: {source_dir}")
    print(f"目标目录 (特征): {edge_feature_dir}")
    print(f"目标目录 (索引): {edge_indices_dir}")
    print("-" * 40)

    moved_count = 0
    skipped_count = 0

    # 遍历源目录中的所有文件
    for filename in os.listdir(source_dir):
        # 检查文件是否为 .pt 文件
        if filename.endswith('.txt'):
            # 构造完整的文件路径
            source_path = os.path.join(source_dir, filename)

            # 根据文件名判断文件类型并移动
            if filename.endswith('_attr.txt'):
                destination_path = os.path.join(edge_feature_dir, filename)
                shutil.move(source_path, destination_path)
                print(f"已移动 (特征): {filename}")
                moved_count += 1
            elif filename.endswith('_index.txt'):
                destination_path = os.path.join(edge_indices_dir, filename)
                shutil.move(source_path, destination_path)
                print(f"已移动 (索引): {filename}")
                moved_count += 1
            else:
                print(f"跳过未知类型 .txt 文件: {filename}")
                skipped_count += 1
        else:
            # 忽略非 .pt 文件，例如子目录或其它文件类型
            # print(f"忽略非 .pt 文件: {filename}") # 避免过多输出
            pass

    print("-" * 40)
    print(f"✅ 所有文件移动完成。")
    print(f"总计移动文件数: {moved_count}")
    print(f"总计跳过文件数 (未知类型 .txt): {skipped_count}")


if __name__ == "__main__":
    # --- 动态路径生成部分 ---

    # 1. 获取当前脚本的绝对路径
    current_script_path = Path(__file__).resolve()

    # 2. 获取目标的基础父目录
    # 假设您的项目结构类似：.../PLM_3D_GTF_Data/
    base_parent_dir = current_script_path.parent.parent

    # 3. 构造源目录
    source_dir = base_parent_dir / "graph_feature/"

    # 4. 构造两个目标目录
    edge_feature_dir = base_parent_dir / "edge_feature"
    edge_indices_dir = base_parent_dir / "edge_indices"

    # -------------------------

    classify_and_move_files(
        str(source_dir),
        str(edge_feature_dir),
        str(edge_indices_dir)
    )