
"""Small training demo for a laptop (CPU is enough).
Uses 100 images per class and logs the run and model to MLflow.
"""

import random

import mlflow
import mlflow.pytorch
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models

# Dataset path and training settings
DATA = "pv/raw/color"
PER_CLASS, EPOCHS, LR, BATCH = 100, 2, 0.001, 32

# Set random seeds for reproducible results
torch.manual_seed(0)
random.seed(0)

# Select GPU if available, otherwise use CPU
device = "cuda" if torch.cuda.is_available() else "cpu"

# Load pretrained MobileNetV3 Small weights
weights = models.MobileNet_V3_Small_Weights.DEFAULT
data = datasets.ImageFolder(DATA, transform=weights.transforms())

# Split dataset into 80% training and 20% testing
TRAIN_SPLIT = 0.8

train_ids, test_ids = [], []

# Select up to 100 images from each class
for c in range(len(data.classes)):
    ids = [i for i, t in enumerate(data.targets) if t == c]
    ids = random.sample(ids, min(PER_CLASS, len(ids)))

    # Divide selected images into training and testing sets
    split = int(len(ids) * TRAIN_SPLIT)
    train_ids += ids[:split]
    test_ids += ids[split:]

# Display dataset information
print(f"Classes: {len(data.classes)}, train: {len(train_ids)}, test: {len(test_ids)}")

# Create DataLoaders to load images in batches of 32
train_loader = DataLoader(Subset(data, train_ids), batch_size=BATCH, shuffle=True)
test_loader = DataLoader(Subset(data, test_ids), batch_size=BATCH)

# Load pretrained MobileNetV3 Small model
model = models.mobilenet_v3_small(weights=weights)

# Freeze feature extraction layers
for p in model.features.parameters():
    p.requires_grad = False

# Replace final classifier layer according to dataset classes
model.classifier[3] = nn.Linear(1024, len(data.classes))

# Move model to selected device
model.to(device)

# Adam optimizer updates only classifier weights
optimizer = torch.optim.Adam(model.classifier.parameters(), lr=LR)

# Set MLflow tracking database and experiment
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("tomato-laptop")

with mlflow.start_run(run_name="laptop-demo"):

    # Log training parameters in MLflow
    mlflow.log_params({"lr": LR, "batch_size": BATCH, "epochs": EPOCHS,
                       "images_per_class": PER_CLASS, "classes": len(data.classes)})

    # Training loop: repeat training for 2 epochs
    for epoch in range(EPOCHS):

        # Set model to training mode
        model.train()

        # Keep frozen feature layers in evaluation mode
        model.features.eval()

        # Initialize total training loss
        total = 0

        # Process training images in batches of 32
        for x, y in train_loader:

            # Move images and labels to CPU or GPU
            x, y = x.to(device), y.to(device)

            # Clear gradients from previous batch
            optimizer.zero_grad()

            # Forward pass: predict classes and calculate loss
            loss = nn.functional.cross_entropy(model(x), y)

            # Backward pass: calculate gradients
            loss.backward()

            # Update classifier weights using optimizer
            optimizer.step()

            # Add current batch loss to total loss
            total += loss.item()

        # Switch model to evaluation mode
        model.eval()
        correct = 0

        # Disable gradient calculation during testing
        with torch.no_grad():

            # Process test images
            for x, y in test_loader:

                # Predict classes and count correct predictions
                correct += (model(x.to(device)).argmax(1).cpu() == y).sum().item()

        # Calculate test accuracy
        acc = correct / len(test_ids)

        # Log training loss and testing accuracy in MLflow
        mlflow.log_metrics({"train_loss": total / len(train_loader), "test_acc": acc}, step=epoch)

        # Print results for current epoch
        print(f"Epoch {epoch + 1}: loss {total / len(train_loader):.3f}, test_acc {acc:.3f}")

    # Save trained model to MLflow
    mlflow.pytorch.log_model(model.cpu(), name="model", serialization_format="pickle")

# Display completion message
print("DONE")


