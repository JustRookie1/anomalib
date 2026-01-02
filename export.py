# -*- coding: UTF-8 -*-
"""
  @Author: mpj
  @Date  : 2024/7/28 下午5:54
  @version V1.0
"""
from anomalib import TaskType
from anomalib.deploy import ExportType
from anomalib.models import Padim, Fastflow, Patchcore
from anomalib.engine import Engine


def main():
    # model = Padim()
    model = Patchcore()
    # model = Fastflow()
    engine = Engine(
        # task=TaskType.SEGMENTATION,
        task=TaskType.CLASSIFICATION,
    )
    engine.export(
        model=model,
        ckpt_path='results/Patchcore/v2.0_model_4/latest/weights/lightning/model.ckpt',
        export_type=ExportType.ONNX,
        # export_type=ExportType.TORCH,
        # export_type=ExportType.OPENVINO,
        # input_size=(256, 256),
        input_size=(224, 224),
        # input_size=(2048, 2048),
    )


if __name__ == '__main__':
    main()
