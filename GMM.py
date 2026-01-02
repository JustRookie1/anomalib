import os
import cv2
import torch
import shutil
import numpy as np
import matplotlib.pyplot as plt
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA
import torchvision.models as models
import torchvision.transforms as transforms


# WideResNet50_2 模型特征提取
def get_wideresnet_model():
    model = models.wide_resnet50_2(pretrained=True)
    model = torch.nn.Sequential(*list(model.children())[:-1])  # 移除分类层
    model.eval()
    return model


# 图片预处理
def preprocess_image(img_path):
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    image = cv2.imread(img_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = transform(image).unsqueeze(0)
    return image


# 提取图片特征
def extract_features(folder_path, model):
    features, image_paths = [], []
    with torch.no_grad():
        for file_name in os.listdir(folder_path):
            if file_name.endswith(('.png','bmp', '.jpg', '.jpeg')):
                img_path = os.path.join(folder_path, file_name)
                image_paths.append(img_path)
                image = preprocess_image(img_path)
                feature = model(image).squeeze().cpu().numpy()
                features.append(feature)
    return np.array(features), image_paths


# 聚类特征
def cluster_features(features, n_clusters=3):
    gmm = GaussianMixture(n_components=n_clusters, random_state=42)
    labels = gmm.fit_predict(features)
    return labels


# 保存聚类结果到文件夹
def save_clustered_images(image_paths, labels, output_path):
    # 如果输出文件夹不存在，则创建它
    if not os.path.exists(output_path):
        os.makedirs(output_path)

    # 为每个聚类创建子文件夹（如果不存在）
    for cluster in set(labels):
        cluster_folder = os.path.join(output_path, f"cluster_{cluster}")
        os.makedirs(cluster_folder, exist_ok=True)

    # 将图片追加到对应的聚类文件夹中
    for img_path, label in zip(image_paths, labels):
        dest_folder = os.path.join(output_path, f"cluster_{label}")
        os.makedirs(dest_folder, exist_ok=True)

        # 确保不覆盖已存在的同名文件
        base_name = os.path.basename(img_path)
        dest_path = os.path.join(dest_folder, base_name)
        counter = 1
        while os.path.exists(dest_path):  # 如果文件已存在，重命名文件
            name, ext = os.path.splitext(base_name)
            dest_path = os.path.join(dest_folder, f"{name}_{counter}{ext}")
            counter += 1

        shutil.copy(img_path, dest_path)


# 降维可视化
def visualize_clusters_2d(features, labels, image_paths):
    pca = PCA(n_components=2)
    reduced_features = pca.fit_transform(features)

    plt.figure(figsize=(10, 6))
    for cluster in set(labels):
        cluster_indices = np.where(labels == cluster)
        plt.scatter(reduced_features[cluster_indices, 0],
                    reduced_features[cluster_indices, 1], label=f"Cluster {cluster}")
    plt.legend()
    plt.title("GMM Clustering Visualization (PCA 2D)")
    plt.xlabel("PCA Component 1")
    plt.ylabel("PCA Component 2")
    plt.show()


# 主函数
if __name__ == "__main__":
    folder_path = r'D:\BOYI\DHW\good'  # 输入文件夹路径
    output_path = r'D:\GMM_test\DHW\good'  # 输出文件夹路径
    n_clusters = 7  # 聚类类别数

    # 加载模型和提取特征
    model = get_wideresnet_model()
    print("提取图片特征...")
    features, image_paths = extract_features(folder_path, model)

    # 聚类
    print("进行 GMM 聚类...")
    labels = cluster_features(features, n_clusters)

    # 保存结果
    print(f"保存结果到 {output_path}...")
    save_clustered_images(image_paths, labels, output_path)

    # 可视化聚类
    print("进行可视化...")
    visualize_clusters_2d(features, labels, image_paths)
    print("任务完成！")
