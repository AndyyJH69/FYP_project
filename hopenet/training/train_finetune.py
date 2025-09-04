import os
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from torchvision import transforms

from hopenet import Hopenet, Bottleneck
from datasets import AFLW2000, AFLW2000_ds
from PIL import Image
from tqdm import tqdm


""" 
==== Dataset Loader ====
class AFLW2000Dataset(torch.utils.data.Dataset):
    def __init__(self, list_path, transform=None):
        self.transform = transform
        self.samples = []
        with open(list_path) as f:
            for line in f:
                parts = line.strip().split()
                img_path = parts[0]
                yaw, pitch, roll = map(float, parts[1:])
                # Normalize angles to [-1, 1] range
                self.samples.append((img_path, torch.tensor([yaw, pitch, roll], dtype=torch.float32) / 99.0))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, angles = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, angles
"""

# ==== Training Config ====
BATCH_SIZE = 16
EPOCHS = 100
LEARNING_RATE = 0.0001
PRETRAINED_PATH = "../hopenet/models/hopenet_robust_alpha1.pkl"

# ==== Transforms ====
transform = transforms.Compose([
    transforms.Resize(224),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# ==== Dataset & Loader ====
# Use AFLW2000 dataset loader from datasets.py
dataset = AFLW2000(
    data_dir="hopenet/training/datasets/AFLW2000/",
    filename_path="hopenet/training/datasets/AFLW2000_list.txt",
    transform=transform,
    img_ext=".jpg",
    annot_ext=".mat"
)
dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

# ==== Load Pretrained Model ====
num_bins = 66  # default for head pose estimation (for yaw, pitch, roll)
model = Hopenet(Bottleneck, [3, 4, 6, 3], num_bins)
state_dict = torch.load(PRETRAINED_PATH)
for key in ["fc_yaw.weight", "fc_yaw.bias", "fc_pitch.weight", "fc_pitch.bias", "fc_roll.weight", "fc_roll.bias"]:
    state_dict.pop(key, None)
model.load_state_dict(state_dict, strict=False)
model.fc_yaw = nn.Linear(2048, 1)
model.fc_pitch = nn.Linear(2048, 1)
model.fc_roll = nn.Linear(2048, 1)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

# ==== Loss and Optimizer ====
criterion = nn.SmoothL1Loss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

# ==== Track losses for plotting ====
loss_per_epoch = []

# ==== Training Loop ====
model.train()
for epoch in range(EPOCHS):
    total_loss = 0
    for batch_idx, (images, labels) in enumerate(tqdm(dataloader, desc=f"Epoch {epoch+1}/{EPOCHS}")):
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()

        yaw_pred, pitch_pred, roll_pred = model(images)

        # Denormalize predictions and labels
        yaw_pred = yaw_pred * 99
        pitch_pred = pitch_pred * 99
        roll_pred = roll_pred * 99
        labels = labels * 99

        loss = criterion(yaw_pred, labels[:, 0:1]) + \
               criterion(pitch_pred, labels[:, 1:2]) + \
               criterion(roll_pred, labels[:, 2:3])
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

        # Show prediction samples in final epoch
        if epoch == EPOCHS - 1 and batch_idx == 0:
            print("Sample predictions (final epoch):")
            for i in range(min(3, images.size(0))):
                print(f"Sample {i+1}:")
                print(f"  Yaw   => Pred: {yaw_pred[i].item():.2f} | True: {labels[i,0].item():.2f}")
                print(f"  Pitch => Pred: {pitch_pred[i].item():.2f} | True: {labels[i,1].item():.2f}")
                print(f"  Roll  => Pred: {roll_pred[i].item():.2f} | True: {labels[i,2].item():.2f}")

    print(f"Epoch {epoch+1}: Loss = {total_loss:.4f}")
    loss_per_epoch.append(total_loss)


# ==== Save New Model ====
os.makedirs('fine_tuned_models', exist_ok=True)
torch.save(model.state_dict(), 'fine_tuned_models/hopenet_aflw2000.pth')
print("Fine-tuned model saved to fine_tuned_models/hopenet_aflw2000.pth")

# ==== Plot Loss Curve ====
plt.figure()
plt.plot(range(1, EPOCHS + 1), loss_per_epoch, marker='o')
plt.title("Training Loss Curve")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.grid(True)
plt.savefig("fine_tuned_models/loss_curve.png")
plt.show()
