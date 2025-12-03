import os
import yaml
import argparse
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.preprocessing import LabelEncoder
from torch.optim.lr_scheduler import ExponentialLR
import numpy as np

from src.dataset import LeaveDataset, get_transforms
from src.model import LeafClassifier
from src.trainer import Trainer, predict_with_voting
from src.utils import seed_everything

def load_config(config_path):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def parse_args():
    parser = argparse.ArgumentParser(description="Leaf Classification Training")
    parser.add_argument('--config', type=str, default='egs/baseline.yaml', help='Path to the config file')
    parser.add_argument('--lr', type=float, help='Learning rate override')
    parser.add_argument('--tag', type=str, default='', help='Tag for filenames')
    parser.add_argument('--no-resnext', action='store_true', help='Disable ResNeXt')
    parser.add_argument('--no-vit', action='store_true', help='Disable ViT')
    parser.add_argument('--no-densenet', action='store_true', help='Disable DenseNet')
    parser.add_argument('--no-efficientnet', action='store_true', help='Disable EfficientNetV2')
    parser.add_argument('--weights', type=float, nargs='+', help='Weights for ensemble voting (e.g. 0.3 0.5 0.2)')
    return parser.parse_args()

def main():
    # Parse args
    args = parse_args()
    
    # Load config
    config = load_config(args.config)
    
    if args.lr:
        config['training']['learning_rate'] = args.lr
        print(f"Overriding learning rate to {args.lr}")
        
    # Override model switches
    if args.no_resnext: config['model']['use_resnext'] = False
    if args.no_vit: config['model']['use_vit'] = False
    if args.no_densenet: config['model']['use_densenet'] = False
    if args.no_efficientnet: config['model']['use_efficientnet'] = False
    
    tag = args.tag
    model_filename = f"best_model_{tag}.pth" if tag else "best_model.pth"
    submission_filename = f"submission_{tag}.csv" if tag else "submission.csv"

    # Set seed
    seed_everything(config['experiment']['seed'])
    
    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load Data
    train_df = pd.read_csv(config['data']['train_csv'])
    test_df = pd.read_csv(config['data']['test_csv'])
    
    # Label Encoding
    label_encoder = LabelEncoder()
    train_df['label'] = label_encoder.fit_transform(train_df['label'])
    np.save("label_encoder.npy", label_encoder.classes_)
    print(f"Encoded {len(label_encoder.classes_)} classes.")
    
    # Transforms
    img_size = config['data'].get('img_size', 320)
    train_transform, test_transform = get_transforms(img_size=img_size)
    
    # Datasets & Dataloaders
    train_dataset = LeaveDataset(
        train_df, 
        root_dir=config['data']['image_root'], 
        transform=train_transform
    )
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=config['data']['batch_size'], 
        shuffle=True, 
        num_workers=config['data']['num_workers']
    )
    
    # Model
    model = LeafClassifier(
        num_classes=len(label_encoder.classes_), 
        img_size=img_size,
        use_resnext=config['model'].get('use_resnext', True),
        use_vit=config['model'].get('use_vit', True),
        use_densenet=config['model'].get('use_densenet', True),
        use_efficientnet=config['model'].get('use_efficientnet', True)
    )
    model = model.to(device)
    
    if torch.cuda.device_count() > 1:
        print(f"Using {torch.cuda.device_count()} GPUs")
        model = nn.DataParallel(model)
        
    # Optimizer & Scheduler
    weight_decay = config['training']['weight_decay']
    if isinstance(weight_decay, str):
        weight_decay = float(weight_decay)
        
    optimizer = torch.optim.Adam(
        model.parameters(), 
        lr=config['training']['learning_rate'],
        weight_decay=weight_decay
    )
    
    scheduler_type = config['training'].get('scheduler', 'exponential')
    if scheduler_type == 'cosine':
        from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
        # T_0: Number of epochs for the first restart
        # T_mult: A factor increases T_i after a restart
        eta_min = config['training'].get('min_lr', 1e-6)
        if isinstance(eta_min, str):
            eta_min = float(eta_min)
            
        scheduler = CosineAnnealingWarmRestarts(
            optimizer, 
            T_0=10, 
            T_mult=1, 
            eta_min=eta_min
        )
        print("Using CosineAnnealingWarmRestarts scheduler")
    else:
        scheduler = ExponentialLR(optimizer, gamma=config['training'].get('scheduler_gamma', 0.95))
        print("Using ExponentialLR scheduler")

    label_smoothing = config['training'].get('label_smoothing', 0.0)
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    print(f"Using CrossEntropyLoss with label_smoothing={label_smoothing}")
    
    # Trainer
    trainer = Trainer(
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        num_epochs=config['experiment']['num_epochs'],
        output_dir=config['experiment']['model_dir'],
        model_filename=model_filename
    )
    
    # Train
    trainer.train(train_loader)
    
    # Inference
    print("Starting Inference...")
    test_dataset = LeaveDataset(
        test_df, 
        root_dir=config['data']['image_root'], 
        transform=test_transform, 
        test=True
    )
    test_loader = DataLoader(
        test_dataset, 
        batch_size=config['data']['batch_size'], 
        shuffle=False, 
        num_workers=config['data']['num_workers']
    )
    
    # Load best model for inference
    best_model_path = os.path.join(config['experiment']['model_dir'], model_filename)
    if os.path.exists(best_model_path):
        state_dict = torch.load(best_model_path)
        # Handle DataParallel loading
        if isinstance(model, nn.DataParallel):
            model.module.load_state_dict(state_dict)
        else:
            model.load_state_dict(state_dict)
        print(f"Loaded best model from {best_model_path} for inference.")
        
    predictions = predict_with_voting(model, test_loader, device, label_encoder.classes_, weights=args.weights)
    
    # Save submission
    submission = pd.read_csv(config['data']['test_csv'])
    submission['label'] = predictions
    
    output_path = os.path.join(config['experiment']['output_dir'], submission_filename)
    if not os.path.exists(config['experiment']['output_dir']):
        os.makedirs(config['experiment']['output_dir'])
        
    submission.to_csv(output_path, index=False)
    print(f"Submission saved to {output_path}")

if __name__ == "__main__":
    main()
