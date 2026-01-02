import os
import shutil

def copy_only_folders(src, dest):
    """
    只复制源文件夹中的文件夹结构，不包含其中的文件。
    :param src: 源文件夹路径
    :param dest: 目标文件夹路径
    """
    for root, dirs, _ in os.walk(src):
        # 计算相对路径
        relative_path = os.path.relpath(root, src)
        # 生成目标路径
        dest_path = os.path.join(dest, relative_path)
        # 如果目标路径不存在，则创建文件夹
        if not os.path.exists(dest_path):
            os.makedirs(dest_path)

# 设置源文件夹和目标文件夹路径
src_folder = r'C:\Users\Administrator\Desktop\images_test'
dest_folder = r'C:\Users\Administrator\Desktop\input_test'

# 调用函数复制文件夹结构
copy_only_folders(src_folder, dest_folder)
print(f"文件夹结构已从 {src_folder} 复制到 {dest_folder}，不包含文件。")
