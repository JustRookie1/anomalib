from anomalib import TaskType
from anomalib.data import Folder


# Import the model and engine
from anomalib.models import Patchcore
from anomalib.engine import Engine

from anomalib.data.utils import TestSplitMode
from anomalib.data.utils import ValSplitMode


def main():
    datamodule = Folder(
        name="NSF",
        root=r"input_test",
        normal_dir=r"good",
        # normal_test_dir="good",
        abnormal_dir="bad",
        test_split_mode=TestSplitMode.FROM_DIR,  # 0.2
        # test_split_mode=TestSplitMode.SYNTHETIC,
        # test_split_ratio=0.5,
        # val_split_mode=ValSplitMode.FROM_TEST,
        val_split_mode=ValSplitMode.SAME_AS_TEST,
        # val_split_ratio=0.5,
        # mask_dir=None,
        task=TaskType.CLASSIFICATION,  # segment
        extensions=('.bmp','.jpg'),
        num_workers=8,
        train_batch_size=16,
        eval_batch_size=16,
        image_size=(224,224),
    )

    datamodule.setup()

    model = Patchcore()
    engine = Engine(
        task=TaskType.CLASSIFICATION,
    )

    # Train a Patchcore model on the given datamodule
    engine.fit(
        datamodule=datamodule,
        model=model
    )


if __name__ == '__main__':
    main()
