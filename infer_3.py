import os
import numpy as np
import torch
import pandas as pd

from anomalib import TaskType
from anomalib.models import Padim, Patchcore
from anomalib.engine import Engine
from torchvision import models, transforms
from PIL import Image
from sklearn.metrics.pairwise import cosine_similarity
from torch.utils.data import Dataset, DataLoader

# 模型路径字典
MODEL_PATHS = {
    "model_0": {
        "ckpt_path": "results/Patchcore/v1.6_model_0/latest/weights/lightning/model.ckpt",
        "data_path": r"D:\GMM\output5_3\model_0",
    },
    "model_1": {
        "ckpt_path": "results/Patchcore/v1.6_model_1/latest/weights/lightning/model.ckpt",
        "data_path": r"D:\GMM\output5_3\model_1",
    },
    "model_2": {
        "ckpt_path": "results/Patchcore/v1.6_model_2/latest/weights/lightning/model.ckpt",
        "data_path": r"D:\GMM\output5_3\model_2",
    },
    "model_3": {
        "ckpt_path": "results/Patchcore/v1.6_model_3/latest/weights/lightning/model.ckpt",
        "data_path": r"D:\GMM\output5_3\model_3",
    },
    "model_4": {
        "ckpt_path": "results/Patchcore/v1.6_model_4/latest/weights/lightning/model.ckpt",
        "data_path": r"D:\GMM\output5_3\model_4",
    },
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
def extract_model_features(model, model_path, cache_dir, use_folders=("good", "bad"), batch_size=32, device="cuda"):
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

def main(training_data_dir, test_data_dir, cache_dir, batch_size=32, device="cuda", similarity_threshold=0.1):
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

    # 模型匹配结果分组
    model_image_mapping = {model_name: [] for model_name in models_features}
    skipped_images = []

    # 遍历测试图片，进行模型匹配
    for img_path, input_feature in test_features.items():
        print(f"\nProcessing image: {os.path.basename(img_path)}")

        # 选择最相似的模型
        similarities = {
            model_name: cosine_similarity([input_feature], [features])[0][0]
            for model_name, features in models_features.items()
        }
        best_model = max(similarities, key=similarities.get)
        best_similarity = similarities[best_model]

        # 检查相似度是否低于阈值
        if best_similarity < similarity_threshold:
            print(f"Skipping image {os.path.basename(img_path)} due to low similarity ({best_similarity:.4f} < {similarity_threshold})")
            skipped_images.append({
                "Image": os.path.basename(img_path),
                "Best Model": best_model,
                "Similarity": best_similarity,
                "Status": "Skipped"
            })
            continue

        # 分配图片到最佳模型
        print(f"Selected Model: {best_model} with similarity {best_similarity:.4f}")
        model_image_mapping[best_model].append((img_path, best_similarity))

    results = []

    # 按模型顺序推理图片
    for model_name, images in model_image_mapping.items():
        if not images:
            print(f"\nNo images matched for model {model_name}. Skipping...")
            continue

        print(f"\nProcessing images for model {model_name}...")

        # 动态加载模型
        model_config = MODEL_PATHS[model_name]
        model = Patchcore() if "Patchcore" in model_config["ckpt_path"] else Padim()
        engine = Engine(task=TaskType.CLASSIFICATION)

        for img_path, similarity in images:
            print(f"Running inference for image: {os.path.basename(img_path)}")

            # 执行推理
            # 执行推理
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

            # 转换 pred_scores 为浮动格式，保留三位小数
            pred_scores_float = round(pred_scores.item(), 3) if pred_scores is not None else None

            # 将 pred_labels 转换为 'Anomaly' 或 'Normal'
            pred_labels_str = "Anomaly" if pred_labels is not None and pred_labels.item() else "Normal"

            # 保存推理结果
            results.append({
                "Image": os.path.basename(img_path),
                "Best Model": model_name,
                "Similarity": similarity,
                "Status": "Processed",
                "Pred Scores": pred_scores_float,  # 保留三位小数的预测分数
                "Pred Labels": pred_labels_str  # 'Anomaly' 或 'Normal'
            })

    # 添加跳过的图片结果
    results.extend(skipped_images)

    # 保存所有图片的匹配信息和推理结果到 Excel 文件
    results_df = pd.DataFrame(results)
    results_df.to_excel("model_matching_results.xlsx", index=False)
    print("\nModel matching results and inference results saved to 'model_matching_results.xlsx'")



if __name__ == "__main__":
    training_data_dir = r"D:\GMM\output5_3"
    test_data_dir = r"D:\BOYI\LZW\good"
    cache_dir = "model_cache"
    main(training_data_dir, test_data_dir, cache_dir, batch_size=32, device="cuda", similarity_threshold=0.1)
