# -*- coding: UTF-8 -*-
"""
  @Author: mpj
  @Date  : 2024/7/28 下午5:32
  @version V1.0
"""

from anomalib import TaskType
from anomalib.models import Patchcore
from anomalib.engine import Engine
import pandas as pd
import os


def save_predictions_to_excel(predictions, excel_path):
    """
    Save prediction details to an Excel file.
    """
    data = []
    for prediction in predictions:
        # 提取图像路径并去除扩展名
        full_path = prediction['image_path'][0]
        filename, _ = os.path.splitext(os.path.basename(full_path))
        score = round(prediction['pred_scores'].item(), 3)  # 保留3位小数
        label = 'Anomaly' if prediction['pred_labels'].item() else 'Normal'
        data.append({
            'Filename': filename,
            'Score': score,
            'Label': label
        })

    df = pd.DataFrame(data)
    df.to_excel(excel_path, index=False)
    print(f"Predictions saved to {excel_path}")

def main():
    model = Patchcore()
    engine = Engine(
       # task=TaskType.SEGMENTATION,
        task=TaskType.CLASSIFICATION,

    )
    results=engine.predict(
        model=model,
        ckpt_path='results/Patchcore/NSF/v0/weights/lightning/model.ckpt',
        data_path=r'input_test/bad',
    )
    # 定义保存 Excel 文件的路径
    excel_path = r'excel/NSF_bad_928.xlsx'

    # 保存推理结果到 Excel
    save_predictions_to_excel(results, excel_path)


if __name__ == '__main__':
    main()