import os

def rename_images_with_number(root_folder):
    """
    对根文件夹中每个子文件夹中的图片文件进行重命名，格式为“子文件夹名称 + 数字”。
    :param root_folder: 根文件夹的路径
    """
    # 遍历根文件夹中的每个子文件夹
    for subdir in os.listdir(root_folder):
        subdir_path = os.path.join(root_folder, subdir)
        if os.path.isdir(subdir_path):  # 检查是否为子文件夹
            # 初始化计数器
            count = 1
            # 遍历子文件夹中的所有文件
            for filename in os.listdir(subdir_path):
                # 检查是否为图片文件（根据扩展名过滤）
                if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.gif', '.bmp', '.tiff')):
                    # 获取文件扩展名
                    file_extension = os.path.splitext(filename)[1]
                    # 构建新的文件名，格式为“子文件夹名称 + 数字 + 扩展名”
                    new_filename = f"{subdir}_{count}{file_extension}"
                    # 获取旧文件的完整路径和新文件的完整路径
                    old_file_path = os.path.join(subdir_path, filename)
                    new_file_path = os.path.join(subdir_path, new_filename)
                    # 重命名文件
                    os.rename(old_file_path, new_file_path)
                    print(f"已重命名: {old_file_path} -> {new_file_path}")
                    # 计数器加一
                    count += 1

# 设置根文件夹路径
root_folder = r'C:\Users\Administrator\Desktop\images_test'

# 调用函数进行重命名操作
rename_images_with_number(root_folder)
