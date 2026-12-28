"""Small training demo for a laptop (CPU is enough).
Uses 100 images per class and logs the run and model to MLflow."""
import random

import mlflow
import mlflow.pytorch
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models

DATA = "pv/raw/color"
PER_CLASS, EPOCHS, LR, BATCH = 100, 2, 0.001, 32

torch.manual_seed(0)
random.seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"

weights = models.MobileNet_V3_Small_Weights.DEFAULT
data = datasets.ImageFolder(DATA, transform=weights.transforms())

TRAIN_SPLIT = 0.8

train_ids, test_ids = [], []
for c in range(len(data.classes)):
    ids = [i for i, t in enumerate(data.targets) if t == c]
    ids = random.sample(ids, min(PER_CLASS, len(ids)))
    split = int(len(ids) * TRAIN_SPLIT)
    train_ids += ids[:split]
    test_ids += ids[split:]

print(f"Classes: {len(data.classes)}, train: {len(train_ids)}, test: {len(test_ids)}")

train_loader = DataLoader(Subset(data, train_ids), batch_size=BATCH, shuffle=True)
test_loader = DataLoader(Subset(data, test_ids), batch_size=BATCH)

model = models.mobilenet_v3_small(weights=weights)
for p in model.features.parameters():
    p.requires_grad = False
model.classifier[3] = nn.Linear(1024, len(data.classes))
model.to(device)
optimizer = torch.optim.Adam(model.classifier.parameters(), lr=LR)

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("tomato-laptop")

with mlflow.start_run(run_name="laptop-demo"):
    mlflow.log_params({"lr": LR, "batch_size": BATCH, "epochs": EPOCHS,
                       "images_per_class": PER_CLASS, "classes": len(data.classes)})
    for epoch in range(EPOCHS):
        model.train()
        model.features.eval()
        total = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = nn.functional.cross_entropy(model(x), y)
            loss.backward()
            optimizer.step()
            total += loss.item()

        model.eval()
        correct = 0
        with torch.no_grad():
            for x, y in test_loader:
                correct += (model(x.to(device)).argmax(1).cpu() == y).sum().item()
        acc = correct / len(test_ids)
        mlflow.log_metrics({"train_loss": total / len(train_loader), "test_acc": acc}, step=epoch)
        print(f"Epoch {epoch + 1}: loss {total / len(train_loader):.3f}, test_acc {acc:.3f}")

    mlflow.pytorch.log_model(model.cpu(), name="model", serialization_format="pickle")

print("DONE")
