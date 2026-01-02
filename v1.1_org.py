import os
import numpy as np
import torch

from anomalib import TaskType
from anomalib.models import Padim, Patchcore
from anomalib.engine import Engine
from torchvision import models, transforms
from PIL import Image
from sklearn.metrics.pairwise import cosine_similarity
from torch.utils.data import Dataset, DataLoader
from concurrent.futures import ThreadPoolExecutor

# 模型路径字典
MODEL_PATHS = {
    "model_0": {
        "ckpt_path": "results/Patchcore/v1.1_model_0/latest/weights/lightning/model.ckpt",
        "data_path": r"C:\Users\Administrator\Desktop\model_Train\v1.1\model_0",
    },

    "model_1": {
        "ckpt_path": "results/Patchcore/v1.1_model_1/latest/weights/lightning/model.ckpt",
        "data_path": r"C:\Users\Administrator\Desktop\model_Train\v1.1\model_1",
    },

    "model_2": {
        "ckpt_path": "results/Patchcore/v1.1_model_2/latest/weights/lightning/model.ckpt",
        "data_path": r"C:\Users\Administrator\Desktop\model_Train\v1.1\model_2",
    },

    "model_3": {
        "ckpt_path": "results/Patchcore/v1.1_model_3/latest/weights/lightning/model.ckpt",
        "data_path": r"C:\Users\Administrator\Desktop\model_Train\v1.1\model_3",
    },


    # 添加更多模型路径
}

# 加载预训练特征提取模型
def load_feature_extractor():
    model = models.wide_resnet50_2(pretrained=True)
    model.eval()
    return model

# 图像预处理
def preprocess_image(image_path):
    preprocess = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    image = Image.open(image_path).convert("RGB")
    return preprocess(image).unsqueeze(0)

# 自定义 Dataset
class ImageDataset(Dataset):
    def __init__(self, image_paths, transform=None):
        self.image_paths = image_paths
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        image = Image.open(image_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image_path, image

# 批量特征提取
def extract_batch_features(model, dataloader, device):
    model.to(device)
    features = {}
    with torch.no_grad():
        for image_paths, images in dataloader:
            images = images.to(device)
            batch_features = model(images)
            batch_features = batch_features.cpu().numpy()
            for img_path, feature in zip(image_paths, batch_features):
                features[img_path] = feature.flatten()
    return features

# 提取测试集特征
def extract_test_features_batch(model, test_images, batch_size=32, device="cuda"):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    dataset = ImageDataset(test_images, transform=transform)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4)

    features_dict = extract_batch_features(model, dataloader, device)
    return features_dict

# 从缓存或重新提取训练集特征
def extract_model_features(model, model_path, cache_dir, use_folders=("good","bad"), batch_size=32, device="cuda"):
    cache_file = os.path.join(cache_dir, f"{os.path.basename(model_path)}_{'_'.join(use_folders)}_features.npy")
    if os.path.exists(cache_file):
        return np.load(cache_file)

    image_paths = []
    for folder in use_folders:
        folder_path = os.path.join(model_path, folder)
        if os.path.isdir(folder_path):
            image_paths.extend([os.path.join(folder_path, img) for img in os.listdir(folder_path) if img.endswith(('.jpg', '.png', 'bmp'))])

    # 创建 DataLoader
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    dataset = ImageDataset(image_paths, transform=transform)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4)

    # 提取特征
    features_dict = extract_batch_features(model, dataloader, device)
    feature_mean = np.mean(list(features_dict.values()), axis=0)

    # 缓存特征
    os.makedirs(cache_dir, exist_ok=True)
    np.save(cache_file, feature_mean)
    return feature_mean

# 选择最相似的模型并调用推理
def select_and_infer(input_features, models_features, model_paths):
    # 计算相似度
    similarities = {
        model_name: cosine_similarity([input_features], [features])[0][0]
        for model_name, features in models_features.items()
    }
    best_model = max(similarities, key=similarities.get)
    best_similarity = similarities[best_model]

    # 打印结果
    print(f"Selected Model: {best_model} with similarity {best_similarity:.4f}")

    # 动态调用推理
    model_config = model_paths[best_model]
    model = Patchcore() if "Patchcore" in model_config["ckpt_path"] else Padim()
    engine = Engine(task=TaskType.CLASSIFICATION)
    engine.predict(
        model=model,
        ckpt_path=model_config["ckpt_path"],
        data_path=model_config["data_path"],
    )

# 主程序
# 主程序
def main(training_data_dir, test_data_dir, cache_dir, batch_size=32, device="cuda"):
    print("Loading feature extractor...")
    feature_extractor = load_feature_extractor()

    print("Extracting training features...")
    models_features = {
        model_name: extract_model_features(feature_extractor, os.path.join(training_data_dir, model_name), cache_dir, batch_size=batch_size, device=device)
        for model_name in os.listdir(training_data_dir) if os.path.isdir(os.path.join(training_data_dir, model_name))
    }

    print("Extracting test features...")
    test_images = [os.path.join(test_data_dir, img) for img in os.listdir(test_data_dir) if img.endswith(('.jpg', '.png', 'bmp'))]
    test_features = extract_test_features_batch(feature_extractor, test_images, batch_size, device)

    # 遍历测试图片，对每张图片进行推理
    for img_path, input_feature in test_features.items():
        print(f"\nProcessing image: {os.path.basename(img_path)}")

        # 选择最相似的模型
        similarities = {
            model_name: cosine_similarity([input_feature], [features])[0][0]
            for model_name, features in models_features.items()
        }
        best_model = max(similarities, key=similarities.get)
        best_similarity = similarities[best_model]

        # 打印结果
        print(f"Selected Model: {best_model} with similarity {best_similarity:.4f}")

        # 动态加载模型并进行推理
        model_config = MODEL_PATHS[best_model]
        model = Patchcore() if "Patchcore" in model_config["ckpt_path"] else Padim()
        engine = Engine(task=TaskType.CLASSIFICATION)
        results = engine.predict(
            model=model,
            ckpt_path=model_config["ckpt_path"],
            data_path=img_path,  # 对单个图片推理
        )

        # 打印推理结果
        print(f"Inference Results for {os.path.basename(img_path)}: {results}")



if __name__ == "__main__":
    training_data_dir = r"C:\Users\Administrator\Desktop\model_Train\v1.1"
    test_data_dir = r"D:\test_all2 _rename"
    cache_dir = "model_cache"
    main(training_data_dir, test_data_dir, cache_dir, batch_size=32, device="cuda")