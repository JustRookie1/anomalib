import os
import glob

# 设置目标文件夹路径
folder_path = r'D:\test_all2 - copy'

# 获取所有图片文件（可以根据需要修改扩展名）
image_files = glob.glob(os.path.join(folder_path, '*.bmp'))+ glob.glob(os.path.join(folder_path, '*.jpg'))

# 设置新的文件名前缀
new_name_prefix = 'test_all2'

# 开始重命名
for i, file_path in enumerate(image_files, start=1):
    # 获取文件扩展名
    file_extension = os.path.splitext(file_path)[1]

    # 创建新的文件名
    new_file_name = f"{new_name_prefix}{i}{file_extension}"

    # 获取新的文件路径
    new_file_path = os.path.join(folder_path, new_file_name)

    # 重命名文件
    os.rename(file_path, new_file_path)

print("图片重命名完成！")