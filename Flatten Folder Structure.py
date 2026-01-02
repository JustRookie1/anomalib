import os
import shutil


def flatten_folder_structure(root_dir):
    # 遍历第一层的类别文件夹
    for class_folder in os.listdir(root_dir):
        class_folder_path = os.path.join(root_dir, class_folder)

        # 确保当前路径是一个文件夹
        if os.path.isdir(class_folder_path):
            # 遍历第二层的"正常"和"异常"文件夹
            for sub_folder in os.listdir(class_folder_path):
                sub_folder_path = os.path.join(class_folder_path, sub_folder)

                # 确保当前路径是一个文件夹
                if os.path.isdir(sub_folder_path):
                    # 遍历第二层文件夹中的所有文件
                    for file_name in os.listdir(sub_folder_path):
                        file_path = os.path.join(sub_folder_path, file_name)

                        # 确保当前路径是一个文件
                        if os.path.isfile(file_path):
                            # 将文件移动到第一层的类别文件夹中
                            shutil.move(file_path, os.path.join(class_folder_path, file_name))

                    # 删除空的第二层文件夹
                    os.rmdir(sub_folder_path)


if __name__ == "__main__":
    root_directory = "E:\images_test"  # 将此处替换为你的根目录路径
    flatten_folder_structure(root_directory)
    print("图片提取并合并完成，第二层文件夹已删除。")
