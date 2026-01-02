# -*- coding: UTF-8 -*-
"""
  @Author: mpj
  @Date  : 2024/7/28 下午5:32
  @version V1.0
"""
from anomalib import TaskType
from anomalib.models import Padim, Patchcore
from anomalib.engine import Engine


def main():
    # model = Padim()
    model = Patchcore()
    engine = Engine(
       # task=TaskType.SEGMENTATION,
         task=TaskType.CLASSIFICATION,
    )
    engine.predict(
        model=model,
        ckpt_path='',
        data_path=r'',
    )


if __name__ == '__main__':
    main()
