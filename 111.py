import argparse
import multiprocessing
import os
import numpy as np
import torch
import pandas as pd
import json
from anomalib import TaskType
from anomalib.models import Padim, Patchcore
from anomalib.engine import Engine
from torchvision import models, transforms
from PIL import Image
from sklearn.metrics.pairwise import cosine_similarity
from torch.utils.data import Dataset, DataLoader


def load_model_paths(json_file="model_path.json"):
    with open(json_file, "r") as file:
        return json.load(file)

MODEL_PATHS = load_model_paths()

# 加载预训练特征提取模型
def load_feature_extractor():
    model = models.wide_resnet50_2(weights='IMAGENET1K_V1')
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
def extract_model_features(model, model_path, cache_dir, use_folders=("good", "bad"), batch_size=32, device="cuda"):
    cache_file = os.path.join(cache_dir, f"{os.path.basename(model_path)}_{'_'.join(use_folders)}_features.npy")
    if os.path.exists(cache_file):
        return np.load(cache_file)

    image_paths = []
    for folder in use_folders:
        folder_path = os.path.join(model_path, folder)
        if os.path.isdir(folder_path):
            image_paths.extend([os.path.join(folder_path, img) for img in os.listdir(folder_path) if
                                img.endswith(('.jpg', '.png', 'bmp'))])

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


def main(training_data_dir, test_data_dir, cache_dir, batch_size=32, device="cuda", similarity_threshold=0.1,
         num_samples_for_selection=16):
    print("Loading feature extractor...")
    feature_extractor = load_feature_extractor()

    print("Extracting training features...")
    models_features = {
        model_name: extract_model_features(
            feature_extractor, os.path.join(training_data_dir, model_name), cache_dir, batch_size=batch_size,
            device=device
        )
        for model_name in os.listdir(training_data_dir) if os.path.isdir(os.path.join(training_data_dir, model_name))
    }

    print("Extracting test features...")
    test_images = [os.path.join(test_data_dir, img) for img in os.listdir(test_data_dir) if
                   img.endswith(('.jpg', '.png', 'bmp'))]
    test_features = extract_test_features_batch(feature_extractor, test_images, batch_size, device)

    # 模型选择逻辑：使用前 num_samples_for_selection 张图片
    print(f"\nSelecting best model using first {num_samples_for_selection} images...")
    sample_features = {img: test_features[img] for img in list(test_features.keys())[:num_samples_for_selection]}
    model_avg_similarities = {}

    for model_name, features in models_features.items():
        similarities = [
            cosine_similarity([input_feature], [features])[0][0]
            for input_feature in sample_features.values()
        ]
        model_avg_similarities[model_name] = np.mean(similarities)

    # 选择平均相似度最高的模型
    best_model = max(model_avg_similarities, key=model_avg_similarities.get)
    print(f"Selected best model: {best_model} with average similarity: {model_avg_similarities[best_model]:.4f}")

    # 加载最佳模型的配置
    model_config = MODEL_PATHS[best_model]
    model = Patchcore() if "Patchcore" in model_config["ckpt_path"] else Padim()
    engine = Engine(task=TaskType.CLASSIFICATION)

    # 推理整个数据集
    results = []
    for img_path, input_feature in test_features.items():
        print(f"Running inference for image: {os.path.basename(img_path)}")

        # 执行推理
        inference_results = engine.predict(
            model=model,
            ckpt_path=model_config["ckpt_path"],
            data_path=img_path,  # 单张图片推理
        )

        # 确保 inference_results 是列表且非空
        if isinstance(inference_results, list) and len(inference_results) > 0:
            result = inference_results[0]  # 获取列表中的第一个字典
            pred_scores = result.get('pred_scores', None)
            pred_labels = result.get('pred_labels', None)
        else:
            pred_scores = None
            pred_labels = None

        # 转换 pred_scores 为浮点格式，保留三位小数
        pred_scores_float = round(pred_scores.item(), 3) if pred_scores is not None else None

        # 根据 pred_scores 阈值（0.55）判断是否为 'Normal' 或 'Anomaly'
        if pred_scores_float is not None:
            pred_labels_str = "Anomaly" if pred_scores_float > 0.55 else "Normal"
        else:
            pred_labels_str = "Unknown"

        # 保存推理结果
        results.append({
            "Image": os.path.basename(img_path),
            "Best Model": best_model,
            "Similarity": model_avg_similarities[best_model],
            "Status": "Processed",
            "Pred Scores": pred_scores_float,  # 保留三位小数的预测分数
            "Pred Labels": pred_labels_str  # 'Anomaly' 或 'Normal'
        })

    # 保存所有图片的匹配信息和推理结果到 Excel 文件
    results_df = pd.DataFrame(results)
    results_df.to_excel("model_matching_results.xlsx", index=False)
    print("\nModel matching results and inference results saved to 'model_matching_results.xlsx'")


if __name__ == "__main__":
    multiprocessing.freeze_support()
    parser = argparse.ArgumentParser(description="Image similarity and anomaly detection.")

    # 设置默认值
    default_training_data_dir = r"C:\Users\Administrator\Desktop\1"
    default_test_data_dir = r"C:\Users\Administrator\Desktop\tset1"

    parser.add_argument(
        "--training_data_dir",
        type=str,
        default=default_training_data_dir,
        help=f"Path to the training data directory (default: {default_training_data_dir})."
    )
    parser.add_argument(
        "--test_data_dir",
        type=str,
        default=default_test_data_dir,
        help=f"Path to the test data directory (default: {default_test_data_dir})."
    )
    parser.add_argument("--cache_dir", type=str, default="model_cache", help="Directory for caching features.")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size for processing images.")
    parser.add_argument("--device", type=str, default="cuda",
                        help="Device to run the computation (e.g., 'cuda' or 'cpu').")
    parser.add_argument("--similarity_threshold", type=float, default=0.1,
                        help="Similarity threshold for anomaly detection.")
    parser.add_argument("--num_samples_for_selection", type=int, default=16,
                        help="Number of samples to select the best model.")

    args, unparsed = parser.parse_known_args()
    main(
        training_data_dir=args.training_data_dir,
        test_data_dir=args.test_data_dir,
        cache_dir=args.cache_dir,
        batch_size=args.batch_size,
        device=args.device,
        similarity_threshold=args.similarity_threshold,
        num_samples_for_selection=args.num_samples_for_selection,
    )
