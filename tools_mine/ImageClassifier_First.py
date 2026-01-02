import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np
import os
import shutil


class ImageClassifier:
    def __init__(self, class_dir, device=None):
        """
        初始化分类器，加载预训练模型和样例图片的特征。

        :param class_dir: 分类样例图片的根目录，每个类别一个子文件夹。
        :param device: 指定设备（默认自动检测是否使用GPU）。
        """
        # 设备选择，默认为自动检测
        self.device = device if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"使用设备: {self.device}")

        # 加载预训练模型，并去掉最后的分类层
        self.model = models.wide_resnet50_2(pretrained=True)
        self.model.fc = nn.Identity()  # 去掉分类层，保留特征提取部分
        self.model = self.model.to(self.device)
        self.model.eval()  # 设置模型为评估模式

        # 定义图像预处理步骤
        self.preprocess = transforms.Compose([
            transforms.Resize(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        # 加载所有类别的特征
        self.class_features = self.load_class_features_in_batch(class_dir)

    def load_images_in_batch(self, image_paths):
        """
        批量加载并预处理图片。
        """
        images = [self.preprocess(Image.open(image_path)) for image_path in image_paths]
        images_batch = torch.stack(images)
        return images_batch.to(self.device)  # 将数据移到指定设备

    def extract_batch_features(self, image_paths):
        """
        批量提取图像特征。
        """
        images_batch = self.load_images_in_batch(image_paths)
        with torch.no_grad():  # 关闭梯度计算
            features_batch = self.model(images_batch)
        return features_batch.cpu().numpy()  # 从GPU转回到CPU进行处理

    def cosine_similarity(self, feature1, feature2):
        """
        计算两个特征向量之间的余弦相似度。
        """
        dot_product = np.dot(feature1, feature2)
        norm1 = np.linalg.norm(feature1)
        norm2 = np.linalg.norm(feature2)
        return dot_product / (norm1 * norm2)

    def load_class_features_in_batch(self, class_dir):
        """
        加载样例图片的特征，每类图片取平均值。
        """
        class_features = {}
        for class_name in os.listdir(class_dir):
            class_path = os.path.join(class_dir, class_name)
            if os.path.isdir(class_path):
                image_paths = [os.path.join(class_path, filename)
                               for filename in os.listdir(class_path)
                               if filename.endswith((".jpg", ".bmp"))]
                if image_paths:
                    features = self.extract_batch_features(image_paths)
                    class_features[class_name] = np.mean(features, axis=0)
        return class_features

    def classify_image(self, image_path):
        """
        对单张图片进行分类，返回最相似的类别及其相似度。
        """
        img_features = self.extract_batch_features([image_path])[0]  # 批处理但只有一张图
        best_class = None
        highest_similarity = 0
        for class_name, class_feature in self.class_features.items():
            similarity = self.cosine_similarity(class_feature, img_features)
            if similarity > highest_similarity:
                highest_similarity = similarity
                best_class = class_name
        return best_class, highest_similarity

    def classify_first_image_and_rest(self, folder_path, output_base_path, similarity_threshold=0.55):
        """
        对文件夹中的第一张图片进行分类，剩余图片自动归类到该类别。

        :param folder_path: 待分类图片的文件夹路径。
        :param output_base_path: 分类后图片存放的文件夹路径。
        :param similarity_threshold: 分类阈值，低于该相似度将图片标记为未分类。
        """
        if not os.path.exists(output_base_path):
            os.makedirs(output_base_path)

        # 获取文件夹中的所有图片
        image_files = [f for f in os.listdir(folder_path) if f.endswith((".jpg", ".bmp"))]

        if not image_files:
            print("没有找到图片。")
            return

        # 对第一张图片进行分类
        first_image_path = os.path.join(folder_path, image_files[0])
        best_class, similarity = self.classify_image(first_image_path)
        print(f"第一张图片 '{image_files[0]}' 分类结果: 类别 = {best_class}, 相似度 = {similarity}")

        if similarity >= similarity_threshold:
            class_output_dir = os.path.join(output_base_path, best_class)
            if not os.path.exists(class_output_dir):
                os.makedirs(class_output_dir)

            # 将第一张图片移动到分类目录
            shutil.copy(first_image_path, os.path.join(class_output_dir, image_files[0]))
            print(f"第一张图片已保存到: {class_output_dir}")

            # 将剩余图片移动到相同的类别目录
            for filename in image_files[1:]:
                img_path = os.path.join(folder_path, filename)
                shutil.copy(img_path, os.path.join(class_output_dir, filename))
                print(f"图片 '{filename}' 已归类到: {class_output_dir}")
        else:
            print(f"第一张图片 '{image_files[0]}' 未能分类（相似度过低）。")
            unclassified_dir = os.path.join(output_base_path, "unclassified")
            if not os.path.exists(unclassified_dir):
                os.makedirs(unclassified_dir)

            shutil.copy(first_image_path, os.path.join(unclassified_dir, image_files[0]))
            print(f"第一张图片已保存到未分类目录。")

            # 处理剩余图片，标记为未分类
            for filename in image_files[1:]:
                img_path = os.path.join(folder_path, filename)
                shutil.copy(img_path, os.path.join(unclassified_dir, filename))
                print(f"图片 '{filename}' 未能分类，保存到未分类目录")


# # 示例使用
# class_dir = r"C:\Users\Administrator\Desktop\images_test"
# output_base_path = r"C:\Users\Administrator\Desktop\output_test"
# folder_to_classify = r"C:\Users\Administrator\Desktop\input_images"
#
# # 初始化分类器
# classifier = ImageClassifier(class_dir)
#
# # 对文件夹中的图片进行分类，第一张图片分类后剩余图片自动归类
# classifier.classify_first_image_and_rest(folder_to_classify, output_base_path)
