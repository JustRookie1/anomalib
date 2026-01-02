import os
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from feature_extraction import extract_features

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

    features_dict = extract_features(model, image_paths, batch_size, device)
    feature_mean = np.mean(list(features_dict.values()), axis=0)

    os.makedirs(cache_dir, exist_ok=True)
    np.save(cache_file, feature_mean)
    return feature_mean

# 模型选择
def select_best_model(models_features, test_features, num_samples_for_selection=16):
    sample_features = {img: test_features[img] for img in list(test_features.keys())[:num_samples_for_selection]}
    model_avg_similarities = {}

    for model_name, features in models_features.items():
        similarities = [
            cosine_similarity([input_feature], [features])[0][0]
            for input_feature in sample_features.values()
        ]
        model_avg_similarities[model_name] = np.mean(similarities)

    best_model = max(model_avg_similarities, key=model_avg_similarities.get)
    return best_model, model_avg_similarities[best_model]
