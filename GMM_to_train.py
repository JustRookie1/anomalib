import os
import shutil
import torch
from torchvision import models, transforms
from torchvision.models import Wide_ResNet50_2_Weights
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
from PIL import Image
import numpy as np
import pandas as pd

# 加载 Wide_ResNet50_2 预训练模型，使用 weights 参数替代 pretrained
model = models.wide_resnet50_2(weights=Wide_ResNet50_2_Weights.IMAGENET1K_V1)
model.eval()
model = torch.nn.Sequential(*list(model.children())[:-1])  # 移除最后一层全连接层

# 定义图像预处理
preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# 定义特征提取函数
def extract_features(image_path):
    image = Image.open(image_path).convert("RGB")
    input_tensor = preprocess(image).unsqueeze(0)
    with torch.no_grad():
        features = model(input_tensor)
    return features.flatten().numpy()

# 输入文件夹和输出文件夹路径
input_folder = r"E:\dataset\images_test"  # 输入文件夹路径
output_folder = r"E:\dataset\output"  # 输出文件夹路径
os.makedirs(output_folder, exist_ok=True)  # 如果输出文件夹不存在，则创建

# 提取所有最低级子文件夹中的图像路径
img_files = []
category_labels = []
subfolder_labels = []

for root, dirs, files in os.walk(input_folder):
    if not dirs:  # 如果没有子文件夹，说明是最低级文件夹
        for file in files:
            if file.endswith(('bmp', '.png', '.jpg', '.jpeg')):
                img_files.append(os.path.join(root, file))
                # 获取该图像文件所属的类别（倒数第二层文件夹名称）和子文件夹名称（bad 或 good）
                category = os.path.basename(os.path.dirname(root))
                subfolder = os.path.basename(root)
                category_labels.append(category)
                subfolder_labels.append(subfolder)

# 检查是否找到了任何图像文件
if not img_files:
    raise ValueError(f"输入文件夹 {input_folder} 中没有找到任何图像文件，请检查路径和文件格式。")

# 提取所有图像的特征
feature_list = []
file_names = []

for img_path in img_files:
    features = extract_features(img_path)
    feature_list.append(features)
    file_names.append(os.path.basename(img_path))  # 保存文件名

# 检查是否提取到任何特征
if not feature_list:
    raise ValueError("未能提取任何图像特征，请检查图像文件和预处理步骤。")

# 将特征转换为矩阵形式
feature_matrix = np.array(feature_list)

# 使用 GMM 进行聚类
n_components = 5  # 假设类别数为 4，可以根据需要调整
gmm = GaussianMixture(n_components=n_components, covariance_type='full')
gmm.fit(feature_matrix)

# 获取聚类标签
labels = gmm.predict(feature_matrix)

# 输出结果到 CSV 文件
output_data = pd.DataFrame({'File Name': file_names, 'Cluster Label': labels, 'Category': category_labels, 'Subfolder': subfolder_labels})
output_csv_path = os.path.join(output_folder, "cluster_results.csv")
output_data.to_csv(output_csv_path, index=False)

# 计算每个类别在每个聚类簇中的分布情况
cluster_summary = pd.DataFrame(columns=['Cluster Label', 'Category', 'Count'])

for label in np.unique(labels):
    for category in np.unique(category_labels):
        count = np.sum((labels == label) & (np.array(category_labels) == category))
        cluster_summary = pd.concat([cluster_summary, pd.DataFrame([{'Cluster Label': label, 'Category': category, 'Count': count}])], ignore_index=True)

# 找出每个类别主要集中在哪个聚类簇中，并移动所有图片到对应的簇文件夹中
category_to_cluster = {}

for category in np.unique(category_labels):
    category_data = cluster_summary[cluster_summary['Category'] == category]
    # 强制将 'Count' 列转换为数值类型，如果无法转换则变为 NaN
    category_data['Count'] = pd.to_numeric(category_data['Count'], errors='coerce')

    main_cluster = category_data.loc[category_data['Count'].idxmax()]['Cluster Label']
    category_to_cluster[category] = main_cluster

# 根据类别的主要聚类簇将所有图片移动到对应文件夹，保留 bad 和 good 结构
for label in np.unique(labels):
    label_folder = os.path.join(output_folder, f"model_{label}")
    os.makedirs(label_folder, exist_ok=True)
    # 创建 bad 和 good 文件夹
    os.makedirs(os.path.join(label_folder, "bad"), exist_ok=True)
    os.makedirs(os.path.join(label_folder, "good"), exist_ok=True)

for img_path, category, subfolder in zip(img_files, category_labels, subfolder_labels):
    cluster_label = category_to_cluster[category]
    dest_folder = os.path.join(output_folder, f"model_{cluster_label}", subfolder)  # 将图片保存到对应簇下的 bad/good 文件夹
    dest_path = os.path.join(dest_folder, os.path.basename(img_path))
    shutil.copy(img_path, dest_path)

# 输出归属结果
print("每个类别的主要归属簇如下：")
for category, cluster in category_to_cluster.items():
    print(f"Category {category}: Cluster {cluster}")

# 保存类别归属结果到 CSV 文件
category_assignment_df = pd.DataFrame(list(category_to_cluster.items()), columns=['Category', 'Cluster Label'])
category_assignment_csv_path = os.path.join(output_folder, "category_assignment_results.csv")
category_assignment_df.to_csv(category_assignment_csv_path, index=False)

# 使用 PCA 将特征降维到 2D 以进行可视化
pca = PCA(n_components=2)
reduced_features = pca.fit_transform(feature_matrix)

# 可视化聚类结果
plt.figure(figsize=(10, 8))
for label in np.unique(labels):
    plt.scatter(reduced_features[labels == label, 0], reduced_features[labels == label, 1], label=f'Cluster {label}')
plt.title("GMM Clustering Results (PCA Reduced)")
plt.xlabel("PCA Component 1")
plt.ylabel("PCA Component 2")
plt.legend()
plt.show()

print(f"聚类结果已保存到 {output_csv_path}")
print(f"图片已根据主要归属分配到对应的文件夹，同时保留了 bad 和 good 分类。")
print(f"类别归属结果已保存到 {category_assignment_csv_path}")
