import os
import pandas as pd


def label_images(root_folder, output_csv):
    """
    对文件夹中的图片进行标记，将图片路径和其所属类别（子文件夹名称）保存到CSV文件中。

    :param root_folder: 根文件夹路径
    :param output_csv: 输出的CSV文件名
    """
    data = []

    # 遍历根文件夹中的每个子文件夹
    for subdir in os.listdir(root_folder):
        subdir_path = os.path.join(root_folder, subdir)
        if os.path.isdir(subdir_path):  # 检查是否为子文件夹
            # 遍历子文件夹中的所有文件
            for filename in os.listdir(subdir_path):
                # 检查是否为图片文件（根据扩展名过滤）
                if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.gif', '.bmp', '.tiff')):
                    # 获取图片的完整路径
                    image_path = os.path.join(subdir_path, filename)
                    # 将图片路径和子文件夹名称作为标签保存
                    data.append({
                        "Image_Path": image_path,
                        "True_Label": subdir  # 使用子文件夹名称作为真实标签
                    })

    # 将数据保存到CSV文件
    df = pd.DataFrame(data)
    df.to_csv(output_csv, index=False)
    print(f"图片路径和真实标签已保存到 {output_csv}")


# 设置根文件夹路径和输出CSV文件名
root_folder = r'C:\Users\Administrator\Desktop\input_test'
output_csv = 'image_labels.csv'

# 调用函数进行标记操作
label_images(root_folder, output_csv)
