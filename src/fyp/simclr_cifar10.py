"""main training interface. simclr as placeholder for now"""
import csv
import json
from datetime import datetime
from pathlib import Path

import torch.utils.data
from lightly.transforms.simclr_transform import SimCLRTransform
from tqdm import tqdm

from fyp import config, evaluate, models, utils_data, utils_src


def main():
        
    utils_src.seed_everything(config.seed)

    run_dir = Path("outputs") / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir.mkdir(parents=True)
    cfg = {
        **{k: v for k, v in vars(config).items() if not k.startswith("_")},
    }
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2))
    with open(run_dir / "metrics.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "loss"])

    raw_data = utils_src.get_dataset(config.trained_on_dataset, "train") 

    #Returns 2 randomly augmented views of the same image. flip and rotation for now
    transform = SimCLRTransform(input_size=config.input_size, vf_prob=config.vf_prob, rr_prob=config.rr_prob)

    dataset_train = utils_data.transformed_dataset(raw_data, transform)
    dataloader_train = torch.utils.data.DataLoader(
        dataset_train,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        drop_last=True,
    )

    device = utils_src.get_device()
    model = models.simclr_model(config.backbone).to(device)
    loss_fn = model.loss_fn
    optimiser = torch.optim.Adam(model.parameters(), lr=config.lr)

    for epoch in range(config.max_epochs):
        model.train()
        total_loss = 0.0
        progress = tqdm(dataloader_train, desc=f"Epoch {epoch + 1}/{config.max_epochs}", leave=False)
        
        for (x0, x1),  _ in progress:
            x0, x1 = x0.to(device), x1.to(device)
            z0, z1 = model(x0), model(x1)
            loss = loss_fn(z0, z1)

            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            total_loss += loss.item()
            progress.set_postfix(loss=f"{loss.item():.4f}")
        
        average_loss = total_loss / len(dataloader_train)
        with open(run_dir / "metrics.csv", "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([epoch + 1, average_loss])
        tqdm.write(f"Epoch {epoch + 1}/{config.max_epochs}, Loss: {average_loss:.4f}")

    torch.save(model.backbone.state_dict(), run_dir / "model.pt")
    eval_results = evaluate.evaluate_run(run_dir)
    tqdm.write(
        f"k-NN accuracy: {eval_results['knn_accuracy']:.2f}%\n"
        f"Linear probe accuracy: {eval_results['linear_probe_accuracy']:.2f}%"
    )


    
            
    



if __name__ == "__main__":
    main()


