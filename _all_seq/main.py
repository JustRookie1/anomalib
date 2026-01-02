import sys
sys.path.append(r"C:\Users\Administrator\Desktop\anomalib-1.1.1\anomalib-1.1.1")
import os
import argparse
from feature_extraction import load_feature_extractor, extract_features
from model_selection import extract_model_features, select_best_model
from anomaly_detection import run_inference
from result_saving import save_results_to_excel
from anomalib.engine import Engine
from anomalib import TaskType
from anomalib.models import Padim, Patchcore



MODEL_PATHS = {
    "model_0": {
        "ckpt_path": r"C:\Users\Administrator\Desktop\anomalib-1.1.1\anomalib-1.1.1\results/Patchcore/v2.0_model_0/latest/weights/lightning/model.ckpt",
        "data_path": r"D:\GMM\output5_4\model_0",
    },
    "model_1": {
        "ckpt_path": r"C:\Users\Administrator\Desktop\anomalib-1.1.1\anomalib-1.1.1\results/Patchcore/v2.0_model_1/latest/weights/lightning/model.ckpt",
        "data_path": r"D:\GMM\output5_4\model_1",
    },
    "model_2": {
        "ckpt_path": r"C:\Users\Administrator\Desktop\anomalib-1.1.1\anomalib-1.1.1\results\Patchcore\v2.0_model_2\latest\weights\lightning\model.ckpt",
        "data_path": r"D:\GMM\output5_4\model_2",
    },
    "model_3": {
        "ckpt_path": r"C:\Users\Administrator\Desktop\anomalib-1.1.1\anomalib-1.1.1\results/Patchcore/v2.0_model_3/latest/weights/lightning/model.ckpt",
        "data_path": r"D:\GMM\output5_4\model_3",
    },
    "model_4": {
        "ckpt_path": r"C:\Users\Administrator\Desktop\anomalib-1.1.1\anomalib-1.1.1\results/Patchcore/v2.0_model_4/latest/weights/lightning/model.ckpt",
        "data_path": r"D:\GMM\output5_4\model_4",
    },
}


def main(training_data_dir, test_data_dir, cache_dir, batch_size=32, device="cuda", similarity_threshold=0.1,
         num_samples_for_selection=16):
    feature_extractor = load_feature_extractor()

    models_features = {
        model_name: extract_model_features(
            feature_extractor, os.path.join(training_data_dir, model_name), cache_dir, batch_size=batch_size,
            device=device
        )
        for model_name in os.listdir(training_data_dir) if os.path.isdir(os.path.join(training_data_dir, model_name))
    }

    test_images = [os.path.join(test_data_dir, img) for img in os.listdir(test_data_dir) if
                   img.endswith(('.jpg', '.png', 'bmp'))]
    test_features = extract_features(feature_extractor, test_images, batch_size, device)

    best_model, best_similarity = select_best_model(models_features, test_features, num_samples_for_selection)

    model_config = MODEL_PATHS[best_model]
    model = Patchcore() if "Patchcore" in model_config["ckpt_path"] else Padim()
    engine = Engine(task=TaskType.CLASSIFICATION)

    results = run_inference(model, engine, test_features, model_config)
    save_results_to_excel(results, "model_matching_results.xlsx")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Image similarity and anomaly detection.")

    # 设置默认值
    default_training_data_dir = r"D:\GMM\output5_4"
    default_test_data_dir = r"D:\input_test\bad"

    parser.add_argument(
        "--training_data_dir",
        type=str,
        default=default_training_data_dir,
        help=f"Path to the training data directory (default: {default_training_data_dir})."
    )
    parser.add_argument(
        "--test_data_dir",
        type=str,
        default=default_test_data_dir,
        help=f"Path to the test data directory (default: {default_test_data_dir})."
    )
    parser.add_argument("--cache_dir", type=str, default="model_cache", help="Directory for caching features.")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size for processing images.")
    parser.add_argument("--device", type=str, default="cuda",
                        help="Device to run the computation (e.g., 'cuda' or 'cpu').")
    parser.add_argument("--similarity_threshold", type=float, default=0.1,
                        help="Similarity threshold for anomaly detection.")
    parser.add_argument("--num_samples_for_selection", type=int, default=16,
                        help="Number of samples to select the best model.")

    args = parser.parse_args()
    main(
        training_data_dir=args.training_data_dir,
        test_data_dir=args.test_data_dir,
        cache_dir=args.cache_dir,
        batch_size=args.batch_size,
        device=args.device,
        similarity_threshold=args.similarity_threshold,
        num_samples_for_selection=args.num_samples_for_selection,
    )
