import os
import shutil

# 设置图片文件类型
IMAGE_EXTENSIONS = ['.jpg', '.jpeg', '.png', '.gif', '.bmp', '.tiff']


def is_image_file(file_name):
    """判断文件是否是图片文件"""
    ext = os.path.splitext(file_name)[1].lower()
    return ext in IMAGE_EXTENSIONS


def copy_images_to_folder(source_folder, target_folder):
    """将源文件夹中的所有图片提取到目标文件夹中"""
    if not os.path.exists(target_folder):
        os.makedirs(target_folder)

    image_count = 0
    for dirpath, _, filenames in os.walk(source_folder):
        for filename in filenames:
            if is_image_file(filename):
                image_count += 1
                # 构建源文件路径
                source_path = os.path.join(dirpath, filename)
                # 构建目标文件路径，避免文件名冲突
                target_path = os.path.join(target_folder, filename)
                base_name, extension = os.path.splitext(filename)
                counter = 1
                # 如果目标文件夹中已经有同名文件，则重命名
                while os.path.exists(target_path):
                    new_filename = f"{base_name}_{counter}{extension}"
                    target_path = os.path.join(target_folder, new_filename)
                    counter += 1
                # 复制文件到目标文件夹
                shutil.copy2(source_path, target_path)

    print(f"成功提取 {image_count} 张图片到 '{target_folder}' 文件夹中。")


if __name__ == "__main__":
    # 源文件夹路径
    source_folder = r"E:\细布纹正常背景标签"  # 替换为实际的源文件夹路径
    # 目标文件夹路径
    target_folder = r"E:\细布纹正常背景标签\nor_all"  # 替换为实际的目标文件夹路径

    # 执行图片提取
    copy_images_to_folder(source_folder, target_folder)