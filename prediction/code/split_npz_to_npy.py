import numpy as np
import os
from pathlib import Path
import sys


def split_npz_to_npy(npz_file_path: str, output_dir: str):
    """
    将一个 .npz 文件拆分成多个 .npy 文件。

    参数:
    npz_file_path (str): 输入的 .npz 文件路径。
    output_dir (str): 保存拆分后 .npy 文件的目录。
    """
    # 检查输入文件是否存在
    npz_path = Path(npz_file_path)
    if not npz_path.exists():
        print(f"错误: 输入文件 '{npz_file_path}' 不存在。")
        return

    # 创建输出目录（如果不存在）
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    print(f"正在加载文件: {npz_path}")

    # 使用 np.load 加载 .npz 文件
    # allow_pickle=True 是为了兼容旧版本或包含非标准数据的 .npz 文件
    data = np.load(npz_path, allow_pickle=True)

    # 遍历 .npz 文件中的所有数组
    for filename in data.files:
        array_data = data[filename]
        # 构造输出文件名，使用 .npz 中原本的键名
        npy_file_path = output_path / f"{filename}.npy"

        print(f"  -> 正在保存 '{filename}' 为 {npy_file_path}")

        # 将每个数组保存为单独的 .npy 文件
        np.save(npy_file_path, array_data)

    print(f"✅ 完成！所有 .npy 文件已保存到目录: {output_path}")


# --- 动态路径生成部分 ---

# 1. 获取当前脚本的绝对路径
current_script_path = Path(__file__).resolve()

# 2. 获取目标的基础父目录
# 假设您的项目结构类似：.../PLM_3D_GTF_Data/PLM_3D_GTF_Data/
base_parent_dir = current_script_path.parent.parent

# 3. 构造所有输入和输出路径，使用原始的硬编码变量名
ESM2_NPZ_FILENAME = "anta_Grem-_all_tokens.npz" # 假设文件名不变

# 输入 NPZ 文件
input_npz_dynamic = base_parent_dir / "esm2_output" / ESM2_NPZ_FILENAME

# 输出 NPY 目录
output_folder_dynamic = base_parent_dir / "all_combined_features_npy"
# -------------------------


# --- 如何使用 ---
if __name__ == "__main__":
    # 请修改这里的路径为你自己的文件路径
    # 示例用法：

    # 使用动态路径替换原有的硬编码路径
    input_npz = str(input_npz_dynamic)
    output_folder = str(output_folder_dynamic)

    # 为了方便在命令行中传入参数，我们也可以这么做
    if len(sys.argv) > 1:
        input_npz = sys.argv[1]
    if len(sys.argv) > 2:
        output_folder = sys.argv[2]

    split_npz_to_npy(input_npz, output_folder)