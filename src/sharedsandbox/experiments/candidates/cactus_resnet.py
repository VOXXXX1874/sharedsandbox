import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
import torch
from torchvision.models import resnet18


epochs_per_fit = 144
torch.manual_seed(42)
started = time.monotonic()
training = pd.read_csv("data/train.csv")
submission = pd.read_csv("data/sample_submission.csv")


def images(table, directory):
    values = np.stack([np.asarray(Image.open(Path("data") / directory / filename).convert("RGB"), dtype=np.uint8)
                       for filename in table.id])
    return torch.tensor(values, device="cuda").permute(0, 3, 1, 2).float().div_(255)


print(json.dumps({"phase": "loading", "epochs_per_fit": epochs_per_fit}), flush=True)
features = images(training, "train")
test_features = images(submission, "test")
targets = torch.tensor(training.has_cactus.to_numpy(), dtype=torch.float32, device="cuda")
train_indices, valid_indices = train_test_split(np.arange(len(training)), test_size=0.2, random_state=42, stratify=training.has_cactus)
train_indices = torch.tensor(train_indices, device="cuda")
valid_indices = torch.tensor(valid_indices, device="cuda")
steps = 0


def fit(indices, stage):
    global steps
    model = resnet18(weights=None, num_classes=1)
    model.conv1 = torch.nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False)
    model.maxpool = torch.nn.Identity()
    model = model.cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs_per_fit)
    for epoch in range(epochs_per_fit):
        model.train()
        order = indices[torch.randperm(len(indices), device="cuda")]
        for batch in order.split(256):
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(model(features[batch]).flatten(), targets[batch])
            loss.backward()
            optimizer.step()
            steps += 1
        scheduler.step()
        print(json.dumps({"phase": stage, "epoch": epoch, "steps": steps, "loss": loss.item(),
                          "elapsed_seconds": time.monotonic() - started}), flush=True)
    return model.eval()


def predict(model, values):
    with torch.no_grad():
        return torch.cat([model(batch).flatten().sigmoid() for batch in values.split(256)]).cpu().numpy()


model = fit(train_indices, "validation")
validation_auc = roc_auc_score(training.has_cactus.iloc[valid_indices.cpu().numpy()], predict(model, features[valid_indices]))
model = fit(torch.arange(len(training), device="cuda"), "full_training")
submission["has_cactus"] = predict(model, test_features)
submission.to_csv("submission.csv", index=False)
work = {"task": "aerial-cactus-identification", "validation_auc": validation_auc, "training_rows": len(training),
        "steps": steps, "fits": 2, "epochs_per_fit": epochs_per_fit, "elapsed_seconds": time.monotonic() - started,
        "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated()}
Path("work.json").write_text(json.dumps(work))
print(json.dumps(work), flush=True)
