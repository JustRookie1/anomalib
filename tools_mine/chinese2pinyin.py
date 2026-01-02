from pathlib import Path
from pypinyin import lazy_pinyin
import shutil
import logging

# 设置日志记录
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


# 转换中文文件名为拼音，并添加前缀
def convert_chinese_to_pinyin(filepath, prefix=''):
    """将包含中文字符的文件名转换为拼音，并添加前缀"""
    filepath = Path(filepath)
    filename = filepath.stem
    suffix = filepath.suffix

    # 判断文件名中是否包含中文字符
    if any('\u4e00' <= char <= '\u9fff' for char in filename):
        # 将中文字符转换为拼音
        pinyin_filename = ''.join(lazy_pinyin(filename))
        new_filename = f"{prefix}{pinyin_filename}{suffix}"  # 添加前缀
        new_filepath = filepath.with_name(new_filename)

        # 重命名文件
        try:
            if not new_filepath.exists():
                shutil.move(str(filepath), str(new_filepath))
                logging.info(f"文件重命名: {filepath} -> {new_filepath}")
            else:
                logging.warning(f"目标文件已存在: {new_filepath}, 跳过重命名.")
        except Exception as e:
            logging.error(f"重命名文件时出错: {e}")
        return new_filepath

    return filepath


# 示例函数，批量处理文件夹中的图片
def process_images_in_directory(directory, prefix=''):
    directory = Path(directory)
    if not directory.is_dir():
        logging.error(f"{directory} 不是有效的文件夹路径")
        return []

    # 获取文件夹中所有的图片文件
    image_files = [f for f in directory.iterdir() if f.suffix.lower() in ['.jpg', '.png', '.bmp', '.jpeg', '.gif']]

    # 逐个检查并处理文件名
    updated_image_files = []
    for image_file in image_files:
        updated_path = convert_chinese_to_pinyin(image_file, prefix)
        updated_image_files.append(str(updated_path))

    return updated_image_files


# 示例使用
if __name__ == "__main__":
    test_data_dir = r"D:\input_test\good"  # 包含中文文件名的文件夹路径
    prefix = "normal"  # 设置前缀
    updated_files = process_images_in_directory(test_data_dir, prefix)
    logging.info("所有文件已更新：")
    for file in updated_files:
        logging.info(file)