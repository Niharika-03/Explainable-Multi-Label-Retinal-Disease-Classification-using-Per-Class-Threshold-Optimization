import os
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms

class RFMiDDataset(Dataset):
    def __init__(self, csv_file, img_dir, transform=None):
        self.df = pd.read_csv(csv_file)
        self.img_dir = img_dir
        self.transform = transform
        
        # Identify label columns automatically
        self.label_cols = [col for col in self.df.columns if col not in ['ID', 'Image', 'Disease_Risk']]
        if not self.label_cols:
            self.label_cols = self.df.columns[2:]

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        
        # Look for the image filename/ID in the row
        # In RFMiD datasets, the image name is usually under 'ID' or 'Image' column
        if 'ID' in self.df.columns:
            img_id = str(row['ID'])
        elif 'Image' in self.df.columns:
            img_id = str(row['Image'])
        else:
            img_id = str(row.iloc[0])
            
        # Ensure it has the .png extension since your folder uses 1.png, 2.png, etc.
        base_name = os.path.splitext(img_id)[0]
        img_name = base_name + ".png"
        
        img_path = os.path.join(self.img_dir, img_name)
        
        # Fallback to .jpg if .png doesn't exist
        if not os.path.exists(img_path):
            img_path = os.path.join(self.img_dir, base_name + ".jpg")
            
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
            
        labels = torch.tensor(row[self.label_cols].values.astype(float), dtype=torch.float32)
        return image, labels

def get_transforms(img_size=224):
    train_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    val_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    return train_transform, val_transform