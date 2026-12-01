import argparse  # reads the run folder from the command line
import json
from datetime import datetime
from pathlib import Path

import torch

from fyp import eval_config, models, utils_data, utils_evaluate, utils_src


def evaluate_run(run_dir: Path) -> dict:
    assert eval_config.probed_layer == "backbone_output", "Only the final backbone output is implemented"
    """Evaluate the backbone saved in run_dir with k-NN and a linear probe. Saves results to run_dir/eval.json."""
    cfg = json.loads((run_dir / "config.json").read_text())  # settings the model was TRAINED with
    utils_src.seed_everything(cfg["seed"]) 

    device = utils_src.get_device()
    backbone, _ = models.get_backbone(cfg.get("backbone"))  # older runs have no "backbone" key; they were all resnet18
    backbone.load_state_dict(torch.load(run_dir / "model.pt", map_location=device))  # put the trained weights into it
    backbone = backbone.to(device)

    transform = utils_data.get_eval_transform_normalise(cfg["input_size"])  # no augmentation, same size as training
    loaders = {}
    for split in ("train", "test"):
        raw = utils_src.get_dataset(cfg["trained_on_dataset"], split)    # same dataset the model was trained on
        dataset = utils_data.transformed_dataset(raw, transform)
        loaders[split] = torch.utils.data.DataLoader(
            dataset,
            batch_size=eval_config.feature_batch_size,
            shuffle=False,                       # order doesn't matter, and a fixed order is easier to debug
            num_workers=eval_config.num_workers,
        )                                        # drop_last defaults to False, so every image is kept
   
    train_features, train_labels = utils_evaluate.extract_features(backbone, loaders["train"], device)
    test_features, test_labels = utils_evaluate.extract_features(backbone, loaders["test"], device)
    train_features, train_labels = train_features.to(device), train_labels.to(device)  # both evaluations run on the GPU if there is one
    test_features, test_labels = test_features.to(device), test_labels.to(device)

    results = {
        "knn_accuracy": utils_evaluate.knn_accuracy_labelled(
            train_features, train_labels, test_features, test_labels,
            k=eval_config.knn_k,
            temperature=eval_config.knn_temperature,
            batch_size=eval_config.knn_batch_size,
        ),
        "linear_probe_accuracy": utils_evaluate.linear_probe_accuracy_labelled(
            train_features, train_labels, test_features, test_labels,
            epochs=eval_config.linear_probe_epochs,
            lr=eval_config.linear_probe_lr,
            batch_size=eval_config.linear_probe_batch_size,
        ),
    }

    eval_dir = run_dir / "eval" / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")                     # new folder inside the run, next to config.json and model.pt
    eval_dir.mkdir(parents=True)                    # exist_ok: re-running doesn't crash if the folder is already there
    eval_settings = {k: v for k, v in vars(eval_config).items() if not k.startswith("_")}  # same trick as config.json in training
    (eval_dir / "eval_config.json").write_text(json.dumps(eval_settings, indent=2))  # the protocol settings used
    (eval_dir / "eval_results.json").write_text(json.dumps(results, indent=2))       # the accuracies
    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate a saved SSL training run.")
    parser.add_argument("run_dir", type=Path, help="folder with config.json and model.pt, e.g. outputs/2026-11-30_23-10-05")
    args = parser.parse_args()

    results = evaluate_run(args.run_dir)
    print(f"k-NN accuracy: {results['knn_accuracy']:.2f}%   Linear probe accuracy: {results['linear_probe_accuracy']:.2f}%")


if __name__ == "__main__":
    main()