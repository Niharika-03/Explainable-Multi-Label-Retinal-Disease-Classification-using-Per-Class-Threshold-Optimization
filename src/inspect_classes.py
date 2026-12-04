import torch
import os
import yaml
import pandas as pd
import numpy as np
from torch.utils.data import DataLoader
from dataset import RFMiDDataset, get_transforms
from models import get_model
from metrics import optimize_thresholds
from sklearn.metrics import classification_report
from tqdm import tqdm

def inspect_model_classes():
    with open("configs/config.yaml", "r") as f:
        config = yaml.safe_load(f)
        
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, val_transform = get_transforms(config['img_size'])
    
    # Load CSV to extract the real disease column names (ignoring the image ID column)
    df_test_meta = pd.read_csv(config['test_csv'])
    # Assuming the first column is 'ID' or 'Image' and the rest are disease labels
    class_names = list(df_test_meta.columns[1:]) 
    
    # Load Validation Set
    val_dataset = RFMiDDataset(
        csv_file=config['val_csv'], 
        img_dir=os.path.join(config['data_dir'], "Evaluation_Set", "Validation"), 
        transform=val_transform
    )
    val_loader = DataLoader(val_dataset, batch_size=config['batch_size'], shuffle=False, num_workers=2)
    
    # Load Test Set
    test_dataset = RFMiDDataset(
        csv_file=config['test_csv'], 
        img_dir=os.path.join(config['data_dir'], "Test_Set", "Test"), 
        transform=val_transform
    )
    test_loader = DataLoader(test_dataset, batch_size=config['batch_size'], shuffle=False, num_workers=2)
    
    # Choose your best model to inspect
    model_name = "swin_tiny"
    loss_type = "focal"
    ckpt_path = f"outputs/checkpoints/{model_name}_{loss_type}_best.pnch" if False else f"outputs/checkpoints/{model_name}_{loss_type}_best.pth"
    
    print(f"\nLoading best checkpoint for inspection: {model_name} ({loss_type})...")
    model = get_model(model_name, config['num_classes']).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()
    
    # Helper to get predictions
    def get_preds(loader, desc):
        preds, targets = [], []
        with torch.no_grad():
            for images, labels in tqdm(loader, desc=desc):
                images = images.to(device)
                outputs = model(images)
                probs = torch.sigmoid(outputs)
                preds.append(probs.cpu())
                targets.append(labels.cpu())
        return torch.cat(preds, dim=0).numpy(), torch.cat(targets, dim=0).numpy()
    
    # 1. Get Val Probs to tune thresholds
    val_probs, val_targets = get_preds(val_loader, "Val Inference")
    optimal_thresholds = optimize_thresholds(val_targets, val_probs)

    # 2. Get Test Probs
    test_probs, test_targets = get_preds(test_loader, "Test Inference")
    
    # 3. Apply Tuned Thresholds
    test_preds_tuned = np.zeros_like(test_probs)
    for c in range(config['num_classes']):
        test_preds_tuned[:, c] = (test_probs[:, c] >= optimal_thresholds[c]).astype(int)
        
    print("\n" + "="*95)
    print(f"PER-CLASS CLASSIFICATION REPORT WITH DISEASE NAMES: {model_name.upper()} ({loss_type.upper()})")
    print("="*95)
    
    # Pass target_names=class_names so it maps indices to actual medical names
    print(classification_report(test_targets, test_preds_tuned, target_names=class_names, zero_division=0))

if __name__ == "__main__":
    inspect_model_classes()