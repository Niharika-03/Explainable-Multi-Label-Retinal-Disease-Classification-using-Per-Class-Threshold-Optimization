import torch
import os
import yaml
from torch.utils.data import DataLoader
from src.dataset import RFMiDDataset, get_transforms
from src.models import get_model
from src.losses import get_loss_fn
from src.engine import train_one_epoch, validate_model
from src.metrics import compute_metrics

def run_experiment(model_name, loss_type, config):
    print(f"\n==============================================")
    print(f"TRAINING: Model = {model_name} | Loss = {loss_type}")
    print(f"==============================================")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_transform, val_transform = get_transforms(config['img_size'])
    
    # Updated to use the correct config keys and image directories
    train_dataset = RFMiDDataset(
        csv_file=config['train_csv'], 
        img_dir=os.path.join(config['data_dir'], "Training_Set", "Training"), 
        transform=train_transform
    )
    val_dataset = RFMiDDataset(
        csv_file=config['val_csv'], 
        img_dir=os.path.join(config['data_dir'], "Evaluation_Set", "Validation"), 
        transform=val_transform
    )
    
    train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=config['batch_size'], shuffle=False, num_workers=2)
    
    model = get_model(model_name, config['num_classes']).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['lr'])
    criterion = get_loss_fn(loss_type)
    
    os.makedirs("outputs/checkpoints", exist_ok=True)
    best_f1 = 0.0
    
    for epoch in range(config['epochs']):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_probs, val_targets = validate_model(model, val_loader, device)
        metrics = compute_metrics(val_targets, val_probs, threshold=0.5)
        print(f"Epoch {epoch+1}/{config['epochs']} | Loss: {train_loss:.4f} | Val Macro-F1: {metrics['macro_f1']:.4f}")
        
        if metrics['macro_f1'] > best_f1:
            best_f1 = metrics['macro_f1']
            ckpt_path = f"outputs/checkpoints/{model_name}_{loss_type}_best.pth"
            torch.save(model.state_dict(), ckpt_path)
            print(f"--> Saved Best Checkpoint: {ckpt_path}")

def main():
    with open("configs/config.yaml", "r") as f:
        config = yaml.safe_load(f)
        
    models_to_test = ["mobilenet_v3", "swin_tiny"]
    losses_to_test = ["bce", "focal"]
    
    for model_name in models_to_test:
        for loss_type in losses_to_test:
            run_experiment(model_name, loss_type, config)
            
    print("\n All 4 model configurations finished training successfully!")

if __name__ == "__main__":
    main()