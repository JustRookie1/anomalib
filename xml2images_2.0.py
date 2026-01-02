import os
import xml.etree.ElementTree as ET
import shutil
import logging

# 设置日志
logging.basicConfig(level=logging.INFO)

# 设置文件夹路径
image_folder = r'H:\labelimg_CYG_QWL_20241119\images'  # 图片文件夹路径
label_folders = [
    r'H:\labelimg_CYG_QWL_20241119\Annotations\bmss',
    r'H:\labelimg_CYG_QWL_20241119\Annotations\chongying',
    r'H:\labelimg_CYG_QWL_20241119\Annotations\jietou',
    r'H:\labelimg_CYG_QWL_20241119\Annotations\laji',
    r'H:\labelimg_CYG_QWL_20241119\Annotations\liangdian',
    r'H:\labelimg_CYG_QWL_20241119\Annotations\qipi',
    r'H:\labelimg_CYG_QWL_20241119\Annotations\tiaohen',
    r'H:\labelimg_CYG_QWL_20241119\Annotations\wuyin',
    r'H:\labelimg_CYG_QWL_20241119\Annotations\yayin',
    r'H:\labelimg_CYG_QWL_20241119\Annotations\zhouyin'
]  # 标签文件夹路径列表

# 遍历每个标签文件夹
for label_folder in label_folders:
    # 获取当前标签文件夹的名称作为子文件夹名称
    folder_name = os.path.basename(label_folder)

    # 创建存放图片的子文件夹路径
    images_subfolder_path = os.path.join(label_folder, folder_name)
    if not os.path.exists(images_subfolder_path):
        os.makedirs(images_subfolder_path)

    for xml_file in os.listdir(label_folder):
        if xml_file.endswith('.xml'):
            xml_path = os.path.join(label_folder, xml_file)
            try:
                tree = ET.parse(xml_path)
                root = tree.getroot()

                # 提取标签名，假设标签在<name>标签中
                labels = [obj.find('name').text for obj in root.findall('object') if obj.find('name') is not None]

                # 检查是否有与当前标签文件夹对应的标签
                if folder_name in labels:
                    # 找到对应的图片，支持bmp和jpg格式
                    image_file_bmp = xml_file.replace('.xml', '.bmp')  # bmp格式
                    image_file_jpg = xml_file.replace('.xml', '.jpg')  # jpg格式

                    # 获取图片路径
                    image_path_bmp = os.path.join(image_folder, image_file_bmp)
                    image_path_jpg = os.path.join(image_folder, image_file_jpg)

                    # 优先复制bmp格式的图片
                    if os.path.exists(image_path_bmp):
                        shutil.copy(image_path_bmp, images_subfolder_path)
                        logging.info(f'Copied {image_file_bmp} to {images_subfolder_path}')
                    # 如果bmp格式的图片不存在，尝试复制jpg格式的图片
                    elif os.path.exists(image_path_jpg):
                        shutil.copy(image_path_jpg, images_subfolder_path)
                        logging.info(f'Copied {image_file_jpg} to {images_subfolder_path}')
                    else:
                        logging.warning(f'Warning: Neither {image_file_bmp} nor {image_file_jpg} exists in {image_folder}')

            except ET.ParseError:
                logging.error(f'Error parsing {xml_path}')
            except Exception as e:
                logging.error(f'An error occurred while processing {xml_path}: {e}')

logging.info("分类完成！")