# -*- coding: UTF-8 -*-
"""
  @Author: mpj
  @Date  : 2024/7/28 下午5:32
  @version V1.1
"""
from anomalib import TaskType
from anomalib.models import Padim, Patchcore
from anomalib.engine import Engine
import pandas as pd
import os


def save_predictions_to_excel(predictions, excel_path, threshold):
    """
    根据阈值保存预测结果到 Excel 文件。
    """
    data = []
    for prediction in predictions:
        # 提取图像路径并去除扩展名
        full_path = prediction['image_path'][0]
        filename, _ = os.path.splitext(os.path.basename(full_path))
        score = round(prediction['pred_scores'].item(), 3)  # 保留3位小数

        # 根据阈值判断标签
        label = 'Anomaly' if score > threshold else 'Normal'
        data.append({
            'Filename': filename,
            'Score': score,
            'Label': label
        })

    # 保存为 Excel 文件
    df = pd.DataFrame(data)
    df.to_excel(excel_path, index=False)
    print(f"Predictions saved to {excel_path}")


def main():
    # 模型选择：使用 Patchcore 模型
    model = Patchcore()
    engine = Engine(
        task=TaskType.CLASSIFICATION,  # 设置为分类任务
    )

    # 模型推理
    results = engine.predict(
        model=model,
        ckpt_path='results/Patchcore/model_1/latest/weights/lightning/model.ckpt',
        data_path=r'C:\Users\Administrator\Desktop\input_test',
    )

    # 定义保存 Excel 文件的路径
    excel_path = r'excel/huanong.xlsx'

    # 设定分类阈值
    threshold = 0.55

    # 保存推理结果到 Excel 文件
    save_predictions_to_excel(results, excel_path, threshold)


if __name__ == '__main__':
    main()
