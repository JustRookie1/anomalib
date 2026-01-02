import os
import shutil
import random

# 设置图片文件类型
IMAGE_EXTENSIONS = ['.jpg', '.jpeg', '.png', '.gif', '.bmp', '.tiff']


def is_image_file(file_name):
    """判断文件是否是图片文件"""
    ext = os.path.splitext(file_name)[1].lower()
    return ext in IMAGE_EXTENSIONS


def get_all_image_paths(root_dir):
    """获取主文件夹及其子文件夹中的所有图片路径"""
    image_paths = []
    for dirpath, _, filenames in os.walk(root_dir):
        for filename in filenames:
            if is_image_file(filename):
                image_paths.append(os.path.join(dirpath, filename))
    return image_paths


def split_files(image_paths, ratio=0.8):
    """按比例随机划分文件"""
    random.shuffle(image_paths)
    split_index = int(len(image_paths) * ratio)
    return image_paths[:split_index], image_paths[split_index:]


def copy_files(image_paths, target_folder, root_folder):
    """复制文件到目标文件夹，并保持原有的目录结构"""
    for image_path in image_paths:
        # 获取相对于 root_folder 的相对路径
        relative_path = os.path.relpath(image_path, root_folder)
        # 目标文件的完整路径
        target_path = os.path.join(target_folder, relative_path)
        # 创建目标文件夹（如果不存在）
        os.makedirs(os.path.dirname(target_path), exist_ok=True)
        # 复制文件
        shutil.copy2(image_path, target_path)


def main(source_folder, folder1, folder2, ratio=0.8):
    # 获取所有图片文件路径
    image_paths = get_all_image_paths(source_folder)

    # 按比例分割文件
    files_folder1, files_folder2 = split_files(image_paths, ratio)

    # 将文件复制到目标文件夹
    print(f"复制 {len(files_folder1)} 个文件到 {folder1}")
    copy_files(files_folder1, folder1, source_folder)

    print(f"复制 {len(files_folder2)} 个文件到 {folder2}")
    copy_files(files_folder2, folder2, source_folder)


if __name__ == "__main__":
    # 源文件夹路径
    source_folder = "D:\BOYI\XBW\good"
    # 目标文件夹
    folder1 = r"D:\BOYI\XBW\good1"
    folder2 = r"D:\BOYI\XBW\good2"
    # 比例
    ratio = 0.5  # 按 80% 和 20% 比例划分

    main(source_folder, folder1, folder2, ratio)