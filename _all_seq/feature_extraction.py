import torch
from torchvision import models, transforms
from data_preprocessing import ImageDataset
from torch.utils.data import DataLoader

# 加载预训练特征提取模型
def load_feature_extractor():
    model = models.wide_resnet50_2(pretrained=True)
    model.eval()
    return model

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

# 提取训练集或测试集特征
def extract_features(model, image_paths, batch_size=32, device="cuda"):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    dataset = ImageDataset(image_paths, transform=transform)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    return extract_batch_features(model, dataloader, device)
