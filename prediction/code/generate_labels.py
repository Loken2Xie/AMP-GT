import os
import numpy as np
from pathlib import Path
import sys


def generate_labels(features_dir: str, labels_dir: str):
    """
    根据文件名生成蛋白质级别的二元标签文件。
    - 如果文件名包含 '_nonAMP_training'，标签为 0 (非抗菌肽)。
    - 否则，标签为 1 (抗菌肽)。

    Args:
        features_dir (str): 存放 ESM2 特征文件的目录。
        labels_dir (str): 存放生成标签文件的目标目录。
    """
    # 确保目标标签目录存在，如果不存在则创建
    Path(labels_dir).mkdir(parents=True, exist_ok=True)

    # 转换为 Path 对象，方便后续操作
    features_path_obj = Path(features_dir)

    if not features_path_obj.is_dir():
        print(f"❌ 错误：特征目录 '{features_dir}' 不存在或不是一个有效目录。")
        sys.exit(1)

    print(f"特征文件目录: {features_dir}")
    print(f"标签输出目录: {labels_dir}")
    print("-" * 30)

    count = 0
    # 遍历特征目录中的所有文件
    for filename in os.listdir(features_dir):
        # 只处理 .npy 文件
        if filename.endswith(".npy"):
            # 获取蛋白质ID (不含后缀)
            protein_id = os.path.splitext(filename)[0]

            # 根据文件名判断标签
            if "_non" in filename:
                label = 0  # 非抗菌肽
            else:
                label = 1  # 抗菌肽

            # 创建标签文件路径
            label_file_path = os.path.join(labels_dir, f"{protein_id}_labels.npy")

            # 将标签保存为 numpy 数组 (dtype=np.float32 是一个好的实践)
            np.save(label_file_path, np.array([label], dtype=np.float32))

            # print(f"Generated label for {protein_id}: {label}") # 调试信息，如果文件过多可能会刷屏
            count += 1

    print("-" * 30)
    print(f"✅ 标签文件生成完成！共处理 {count} 个特征文件。")


if __name__ == "__main__":
    # --- 动态路径生成部分 ---

    # 1. 获取当前脚本的绝对路径
    # Path(__file__).resolve() 确保路径是绝对路径
    current_script_path = Path(__file__).resolve()

    # 2. 获取目标的基础父目录
    # 假设您的项目结构类似：.../PLM_3D_GTF_Data/
    base_parent_dir = current_script_path.parent.parent

    # 3. 构造特征输入目录: [基础父目录]/all_combined_features_npy/
    esm2_features_path = base_parent_dir / "all_combined_features_npy"

    # 4. 构造标签输出目录: [基础父目录]/AMP_labels/
    labels_output_path = base_parent_dir / "AMP_labels"

    # -------------------------

    print("开始生成标签文件...")
    # 将 Path 对象转换为字符串传递给函数
    generate_labels(str(esm2_features_path), str(labels_output_path))
    print("程序运行结束。")