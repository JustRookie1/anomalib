

def run_inference(model, engine, test_features, model_config):
    results = []
    for img_path, input_feature in test_features.items():
        inference_results = engine.predict(
            model=model,
            ckpt_path=model_config["ckpt_path"],
            data_path=img_path,  # 单张图片推理
        )

        if isinstance(inference_results, list) and len(inference_results) > 0:
            result = inference_results[0]
            pred_scores = result.get('pred_scores', None)
            pred_labels = result.get('pred_labels', None)
        else:
            pred_scores = None
            pred_labels = None

        pred_scores_float = round(pred_scores.item(), 3) if pred_scores is not None else None
        pred_labels_str = "Anomaly" if pred_scores_float > 0.55 else "Normal" if pred_scores_float is not None else "Unknown"

        results.append({
            "Image": img_path,
            "Pred Scores": pred_scores_float,
            "Pred Labels": pred_labels_str,
        })
    return results
