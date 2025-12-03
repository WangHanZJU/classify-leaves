import os
import yaml
import argparse
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.preprocessing import LabelEncoder
from tqdm.auto import tqdm
import numpy as np

from src.dataset import LeaveDataset, get_transforms
from src.model import LeafClassifier
from src.utils import seed_everything

def load_config(config_path):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def parse_args():
    parser = argparse.ArgumentParser(description="Leaf Classification Ensemble Inference")
    parser.add_argument('--config', type=str, default='egs/baseline.yaml', help='Path to the config file')
    parser.add_argument('--checkpoints', type=str, nargs='+', required=True, help='List of checkpoint paths')
    parser.add_argument('--output', type=str, default='submission_ensemble.csv', help='Output submission file name')
    parser.add_argument('--tta', action='store_true', help='Enable Test Time Augmentation (8x: D4 Group)')
    return parser.parse_args()

def load_model(checkpoint_path, num_classes, img_size, device):
    # Determine model configuration based on filename or assume single model
    # For simplicity, we load a LeafClassifier and enable only the relevant branch
    # based on the filename convention we established: "best_model_resnext_only.pth"
    
    use_resnext = "resnext" in checkpoint_path
    use_vit = "vit" in checkpoint_path
    use_densenet = "densenet" in checkpoint_path
    use_efficientnet = "efficientnet" in checkpoint_path
    
    # If none matched (e.g. full model), enable all? Or assume it's a specific single model?
    # If the user provides "best_model_lr0.0008.pth" (full model), all flags might be false.
    # Let's handle the "only" case specifically as requested for ablation voting.
    
    if not (use_resnext or use_vit or use_densenet or use_efficientnet):
        # Fallback: enable all if filename doesn't specify "only"
        use_resnext = True
        use_vit = True
        use_densenet = True
        use_efficientnet = True
    
    print(f"Loading {checkpoint_path} | ResNeXt: {use_resnext}, ViT: {use_vit}, DenseNet: {use_densenet}, EfficientNet: {use_efficientnet}")

    model = LeafClassifier(
        num_classes=num_classes,
        img_size=img_size,
        use_resnext=use_resnext,
        use_vit=use_vit,
        use_densenet=use_densenet,
        use_efficientnet=use_efficientnet
    )
    
    state_dict = torch.load(checkpoint_path, map_location=device)
    
    # Handle DataParallel wrapping if it exists in checkpoint
    if list(state_dict.keys())[0].startswith('module.'):
        state_dict = {k[7:]: v for k, v in state_dict.items()}
        
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model

def main():
    args = parse_args()
    config = load_config(args.config)
    seed_everything(config['experiment']['seed'])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load Data
    test_df = pd.read_csv(config['data']['test_csv'])
    label_encoder_classes = np.load("label_encoder.npy", allow_pickle=True)
    num_classes = len(label_encoder_classes)
    
    img_size = config['data'].get('img_size', 320)
    _, test_transform = get_transforms(img_size=img_size)
    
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
    
    # Load all models
    models = []
    for ckpt in args.checkpoints:
        model = load_model(ckpt, num_classes, img_size, device)
        models.append(model)
        
    print(f"Loaded {len(models)} models for ensemble.")
    
    # Inference
    all_predictions = []
    
    with torch.no_grad():
        for inputs in tqdm(test_loader, desc="Ensemble Inference"):
            inputs = inputs.to(device)
            
            # Prepare TTA inputs
            tta_inputs = [inputs]
            if args.tta:
                # 1. Horizontal Flip
                tta_inputs.append(torch.flip(inputs, dims=[3]))
                # 2. Vertical Flip
                tta_inputs.append(torch.flip(inputs, dims=[2]))
                # 3. Rotate 180 (H+V Flip)
                tta_inputs.append(torch.flip(inputs, dims=[2, 3]))
                # 4. Rotate 90
                tta_inputs.append(torch.rot90(inputs, k=1, dims=[2, 3]))
                # 5. Rotate 270
                tta_inputs.append(torch.rot90(inputs, k=3, dims=[2, 3]))
                # 6. Rotate 90 + H Flip
                tta_inputs.append(torch.flip(torch.rot90(inputs, k=1, dims=[2, 3]), dims=[3]))
                # 7. Rotate 270 + H Flip
                tta_inputs.append(torch.flip(torch.rot90(inputs, k=3, dims=[2, 3]), dims=[3]))
            
            batch_logits = []
            for model in models:
                # Compute outputs for all TTA versions
                model_tta_logits = []
                for inp in tta_inputs:
                    outputs = model(inp)
                    # outputs is a list of tensors (one per active branch)
                    if len(outputs) > 1:
                        logit = torch.stack(outputs).mean(dim=0)
                    else:
                        logit = outputs[0]
                    model_tta_logits.append(logit)
                
                # Average over TTA versions for this model
                model_avg_logit = torch.stack(model_tta_logits).mean(dim=0)
                batch_logits.append(model_avg_logit)
            
            # Stack logits from all models: [num_models, batch_size, num_classes]
            stacked_logits = torch.stack(batch_logits)
            
            # Voting: Average logits across all models
            # (This is equivalent to soft voting)
            avg_logits = stacked_logits.mean(dim=0)
            
            # Get predictions
            preds = avg_logits.argmax(dim=1)
            all_predictions.extend(preds.cpu().numpy())
            
    # Decode labels
    final_labels = label_encoder_classes[all_predictions]
    
    # Save submission
    submission = pd.read_csv(config['data']['test_csv'])
    submission['label'] = final_labels
    
    output_dir = config['experiment']['output_dir']
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    output_path = os.path.join(output_dir, args.output)
    submission.to_csv(output_path, index=False)
    print(f"Ensemble submission saved to {output_path}")

if __name__ == "__main__":
    main()
