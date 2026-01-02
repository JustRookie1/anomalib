import cv2
import numpy as np
import random
import os


def fill_image_with_color(image_path, color, output_path, index):
    # 读取图像
    image = cv2.imread(image_path)
    if image is None:
        print(f"无法读取图像文件: {image_path}")
        return

    # 获取图像的高和宽
    img_height, img_width, _ = image.shape

    # 随机选择从左侧开始还是从右侧开始填充
    from_left = random.choice([True, False])
    if from_left:
        x = 0  # 从左侧开始
        width = random.randint(1, img_width)  # 随机生成宽度，确保不会超出图像宽度
    else:
        width = random.randint(1, img_width)  # 随机生成宽度，确保不会超出图像宽度
        x = img_width - width  # 从右侧开始

    height = img_height  # 高度固定为图像的高度

    # 计算填充区域的坐标，确保不会超出图像范围
    x_end = min(x + width, img_width)
    y_end = img_height

    # 使用指定的颜色填充图像的一部分
    image[0:y_end, x:x_end] = color

    # 保存结果图像
    output_file = os.path.join(output_path, f'filled_image_color_{index}.bmp')
    cv2.imwrite(output_file, image)


def fill_image_with_brightness(image_path, output_path, index):
    # 读取图像
    image = cv2.imread(image_path)
    if image is None:
        print(f"无法读取图像文件: {image_path}")
        return

    # 获取图像的高和宽
    img_height, img_width, _ = image.shape

    # 随机选择从左侧开始还是从右侧开始填充
    from_left = random.choice([True, False])
    if from_left:
        x = 0  # 从左侧开始
        width = random.randint(1, img_width)  # 随机生成宽度，确保不会超出图像宽度
    else:
        width = random.randint(1, img_width)  # 随机生成宽度，确保不会超出图像宽度
        x = img_width - width  # 从右侧开始

    height = img_height  # 高度固定为图像的高度

    # 计算填充区域的坐标，确保不会超出图像范围
    x_end = min(x + width, img_width)
    y_end = img_height

    # 随机生成亮度值并创建亮度填充区域
    brightness_value = random.randint(100, 200)  # 亮度值在50到200之间随机生成
    brightness_overlay = np.full((height, width, 3), (brightness_value, brightness_value, brightness_value),
                                 dtype=np.uint8)

    # 将亮度叠加到图像填充区域
    image[0:y_end, x:x_end] = cv2.addWeighted(image[0:y_end, x:x_end], 0.9, brightness_overlay, 0.1, 0)

    # 保存结果图像
    output_file = os.path.join(output_path, f'filled_image_brightness_{index}.bmp')
    cv2.imwrite(output_file, image)


def batch_fill_images(image_path, color, output_path, num_images):
    # 创建输出文件夹（如果不存在）
    if not os.path.exists(output_path):
        os.makedirs(output_path)

    # 批量生成颜色填充图像
    for i in range(num_images):
        fill_image_with_color(image_path, color, output_path, i)

    # 批量生成亮度填充图像
    for i in range(num_images):
        fill_image_with_brightness(image_path, output_path, i)


# 图像路径和填充参数
image_path = r"C:\Users\Administrator\Desktop\images_test\LZW_hong\good\LZW_hong_5.bmp"# 替换为你的图像文件路径
color = (128, 128, 128)  # RGB 颜色，绿色
output_path = r'C:\Users\Administrator\Desktop\images_test\LZW_hong\good'  # 输出文件夹
num_images = 3  # 生成的图像数量

batch_fill_images(image_path, color, output_path, num_images)
