import os
import threading
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image, ImageTk
import numpy as np
import shutil
import tkinter as tk
from tkinter import filedialog, messagebox
from tkinter import ttk


class ImageClassifier:
    def __init__(self, class_dir, device=None):
        self.device = device if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"使用设备: {self.device}")
        self.model = models.wide_resnet50_2(pretrained=True)
        self.model.fc = nn.Identity()
        self.model = self.model.to(self.device)
        self.model.eval()

        self.preprocess = transforms.Compose([
            transforms.Resize(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        self.class_features = self.load_class_features_in_batch(class_dir)

    def load_images_in_batch(self, image_paths):
        images = [self.preprocess(Image.open(image_path)) for image_path in image_paths]
        images_batch = torch.stack(images)
        return images_batch.to(self.device)

    def extract_batch_features(self, image_paths):
        images_batch = self.load_images_in_batch(image_paths)
        with torch.no_grad():
            features_batch = self.model(images_batch)
        return features_batch.cpu().numpy()

    def cosine_similarity(self, feature1, feature2):
        dot_product = np.dot(feature1, feature2)
        norm1 = np.linalg.norm(feature1)
        norm2 = np.linalg.norm(feature2)
        return dot_product / (norm1 * norm2)

    def load_class_features_in_batch(self, class_dir):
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
        img_features = self.extract_batch_features([image_path])[0]
        best_class = None
        highest_similarity = 0
        for class_name, class_feature in self.class_features.items():
            similarity = self.cosine_similarity(class_feature, img_features)
            if similarity > highest_similarity:
                highest_similarity = similarity
                best_class = class_name
        return best_class, highest_similarity

    def classify_first_image_and_rest(self, folder_path, output_base_path, progress_callback, similarity_threshold=0.55):
        if not os.path.exists(output_base_path):
            os.makedirs(output_base_path)

        image_files = [f for f in os.listdir(folder_path) if f.endswith((".jpg", ".bmp"))]

        if not image_files:
            progress_callback("没有找到图片。")
            return

        first_image_path = os.path.join(folder_path, image_files[0])
        best_class, similarity = self.classify_image(first_image_path)
        progress_callback(f"第一张图片 '{image_files[0]}' 分类结果: 类别 = {best_class}, 相似度 = {similarity}")

        if similarity >= similarity_threshold:
            class_output_dir = os.path.join(output_base_path, best_class)
            if not os.path.exists(class_output_dir):
                os.makedirs(class_output_dir)

            shutil.copy(first_image_path, os.path.join(class_output_dir, image_files[0]))
            progress_callback(f"第一张图片已保存到: {class_output_dir}")

            for filename in image_files[1:]:
                img_path = os.path.join(folder_path, filename)
                shutil.copy(img_path, os.path.join(class_output_dir, filename))
                progress_callback(f"图片 '{filename}' 已归类到: {class_output_dir}")
        else:
            progress_callback(f"第一张图片 '{image_files[0]}' 未能分类。")
            unclassified_dir = os.path.join(output_base_path, "unclassified")
            if not os.path.exists(unclassified_dir):
                os.makedirs(unclassified_dir)

            shutil.copy(first_image_path, os.path.join(unclassified_dir, image_files[0]))
            progress_callback(f"第一张图片已保存到未分类目录。")

            for filename in image_files[1:]:
                img_path = os.path.join(folder_path, filename)
                shutil.copy(img_path, os.path.join(unclassified_dir, filename))
                progress_callback(f"图片 '{filename}' 未能分类，保存到未分类目录")


class App:
    def __init__(self, root):
        self.root = root
        self.root.title("图片分类器")

        self.class_dir = ""
        self.folder_to_classify = ""
        self.output_base_path = ""
        self.first_image = None

        # UI Elements
        self.label_class_dir = tk.Label(root, text="样例图片目录:")
        self.label_class_dir.grid(row=0, column=0)
        self.entry_class_dir = tk.Entry(root, width=40)
        self.entry_class_dir.grid(row=0, column=1)
        self.button_class_dir = tk.Button(root, text="浏览", command=self.select_class_dir)
        self.button_class_dir.grid(row=0, column=2)

        self.label_folder_to_classify = tk.Label(root, text="待分类图片目录:")
        self.label_folder_to_classify.grid(row=1, column=0)
        self.entry_folder_to_classify = tk.Entry(root, width=40)
        self.entry_folder_to_classify.grid(row=1, column=1)
        self.button_folder_to_classify = tk.Button(root, text="浏览", command=self.select_folder_to_classify)
        self.button_folder_to_classify.grid(row=1, column=2)

        self.label_output_base_path = tk.Label(root, text="输出目录:")
        self.label_output_base_path.grid(row=2, column=0)
        self.entry_output_base_path = tk.Entry(root, width=40)
        self.entry_output_base_path.grid(row=2, column=1)
        self.button_output_base_path = tk.Button(root, text="浏览", command=self.select_output_base_path)
        self.button_output_base_path.grid(row=2, column=2)

        # Threshold Input
        self.label_threshold = tk.Label(root, text="分类相似度阈值:")
        self.label_threshold.grid(row=3, column=0)
        self.entry_threshold = tk.Entry(root, width=10)
        self.entry_threshold.grid(row=3, column=1)
        self.entry_threshold.insert(0, "0.55")  # 默认值

        self.button_classify = tk.Button(root, text="开始分类", command=self.start_classification_thread)
        self.button_classify.grid(row=4, column=1)

        # Image Preview
        self.label_image_preview = tk.Label(root, text="第一张图片预览:")
        self.label_image_preview.grid(row=5, column=0)
        self.image_label = tk.Label(root)
        self.image_label.grid(row=6, column=1)

        self.progress = ttk.Label(root, text="")
        self.progress.grid(row=7, column=1)

    def select_class_dir(self):
        self.class_dir = filedialog.askdirectory()
        self.entry_class_dir.insert(0, self.class_dir)

    def select_folder_to_classify(self):
        self.folder_to_classify = filedialog.askdirectory()
        self.entry_folder_to_classify.insert(0, self.folder_to_classify)
        self.show_first_image()  # 显示第一张图片

    def select_output_base_path(self):
        self.output_base_path = filedialog.askdirectory()
        self.entry_output_base_path.insert(0, self.output_base_path)

    def update_progress(self, text):
        self.progress.config(text=text)
        self.root.update_idletasks()

    def show_first_image(self):
        image_files = [f for f in os.listdir(self.folder_to_classify) if f.endswith((".jpg", ".bmp"))]
        if not image_files:
            return

        first_image_path = os.path.join(self.folder_to_classify, image_files[0])

        # 加载并显示第一张图片
        img = Image.open(first_image_path)
        img.thumbnail((200, 200))  # 缩放图像以适合UI
        self.first_image = ImageTk.PhotoImage(img)

        # 更新图像显示标签
        self.image_label.config(image=self.first_image)
        self.image_label.image = self.first_image

    def start_classification_thread(self):
        classification_thread = threading.Thread(target=self.start_classification)
        classification_thread.start()

    def start_classification(self):
        if not self.class_dir or not self.folder_to_classify or not self.output_base_path:
            messagebox.showwarning("警告", "请先选择所有目录！")
            return

        # 获取分类阈值
        try:
            threshold = float(self.entry_threshold.get())
        except ValueError:
            messagebox.showerror("错误", "分类相似度阈值无效，请输入一个有效数字！")
            return

        # 初始化分类器
        classifier = ImageClassifier(self.class_dir)
        classifier.classify_first_image_and_rest(
            self.folder_to_classify, self.output_base_path, self.update_progress, similarity_threshold=threshold
        )


# 创建主窗口
root = tk.Tk()
app = App(root)
root.mainloop()
