import os
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score
import torch
from torch import nn, optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, models
from PIL import Image

# Paths
train_csv_path = "./input/aerial-cactus-identification/train.csv"
train_images_path = "./input/aerial-cactus-identification/train"
test_images_path = "./input/aerial-cactus-identification/test"
sample_submission_path = "./input/aerial-cactus-identification/sample_submission.csv"
submission_path = "./submission/submission.csv"


# Dataset class
class CactusDataset(Dataset):
    def __init__(self, dataframe, image_dir, transform=None):
        self.dataframe = dataframe
        self.image_dir = image_dir
        self.transform = transform

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, idx):
        img_name = os.path.join(self.image_dir, self.dataframe.iloc[idx, 0])
        image = Image.open(img_name)
        label = self.dataframe.iloc[idx, 1]
        if self.transform:
            image = self.transform(image)
        return image, label


# Transformations
transform = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)

# Load train data
train_df = pd.read_csv(train_csv_path)

# 5-fold cross-validation
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
val_accuracies = []

for fold, (train_idx, val_idx) in enumerate(
    skf.split(train_df, train_df["has_cactus"])
):
    print(f"Fold {fold + 1}")
    train_data = train_df.iloc[train_idx].reset_index(drop=True)
    val_data = train_df.iloc[val_idx].reset_index(drop=True)

    train_dataset = CactusDataset(train_data, train_images_path, transform=transform)
    val_dataset = CactusDataset(val_data, train_images_path, transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

    # Model
    model = models.densenet121(pretrained=True)
    model.classifier = nn.Linear(model.classifier.in_features, 1)
    model = model.to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # Training
    for epoch in range(5):
        model.train()
        for images, labels in train_loader:
            images, labels = images.to(device), labels.float().unsqueeze(1).to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

    # Validation
    model.eval()
    val_preds, val_labels = [], []
    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            outputs = torch.sigmoid(model(images)).cpu().numpy()
            val_preds.extend(outputs)
            val_labels.extend(labels.numpy())
    val_preds = [1 if p > 0.5 else 0 for p in val_preds]
    val_accuracy = accuracy_score(val_labels, val_preds)
    val_accuracies.append(val_accuracy)
    print(f"Validation Accuracy for Fold {fold + 1}: {val_accuracy}")

print(f"Mean Validation Accuracy: {sum(val_accuracies) / len(val_accuracies)}")

# Test predictions
test_df = pd.read_csv(sample_submission_path)
test_dataset = CactusDataset(test_df, test_images_path, transform=transform)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

model.eval()
test_preds = []
with torch.no_grad():
    for images, _ in test_loader:
        images = images.to(device)
        outputs = torch.sigmoid(model(images)).cpu().numpy()
        test_preds.extend(outputs)

test_df["has_cactus"] = [1 if p > 0.5 else 0 for p in test_preds]
os.makedirs("./submission", exist_ok=True)
test_df.to_csv(submission_path, index=False)
print(f"Submission file saved to {submission_path}")
