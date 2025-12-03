import os
import cv2
import torch
import numpy as np
import pandas as pd
import albumentations
from albumentations.pytorch.transforms import ToTensorV2
from torch.utils.data import Dataset

class LeaveDataset(Dataset):
    def __init__(self, csv_file, root_dir, transform=None, test=False, label_encoder=None):
        super().__init__()
        self.data = csv_file
        self.root_dir = root_dir
        self.image_paths = list(self.data['image'])
        self.test = test
        self.transform = transform
        
        if not self.test and 'label' in self.data.columns:
            self.labels = list(self.data['label'].astype(int))
        
    def __getitem__(self, idx):
        # Handle absolute or relative paths
        img_path = self.image_paths[idx]
        if not os.path.isabs(img_path):
            img_path = os.path.join(self.root_dir, img_path)
            
        image = cv2.imread(img_path)
        if image is None:
            raise FileNotFoundError(f"Image not found: {img_path}")
            
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if self.transform is not None:
            image = self.transform(image=image)['image']

        # 3.py logic: "Convert to the required shape" - ToTensorV2 handles this usually (HWC -> CHW)
        # But 3.py had: image = torch.from_numpy(image).float().permute(2, 0, 1)
        # If ToTensorV2 is used, it returns a tensor.
        # Let's stick to the transforms defined below which use ToTensorV2.
        
        if not self.test:
            label = torch.tensor(self.labels[idx]).long() 
            return image, label
        else:
            return image

    def __len__(self):
        return len(self.image_paths)

def get_transforms(img_size=320):
    train_transform = albumentations.Compose([
        albumentations.Resize(img_size, img_size),
        albumentations.HorizontalFlip(p=0.5),
        albumentations.VerticalFlip(p=0.5),
        albumentations.Rotate(limit=180, p=0.7),
        albumentations.RandomBrightnessContrast(),
        albumentations.ShiftScaleRotate(shift_limit=0.2, scale_limit=0.1, rotate_limit=0, p=0.5),
        albumentations.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])

    test_transform = albumentations.Compose([
        albumentations.Resize(img_size, img_size),
        albumentations.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])
    
    return train_transform, test_transform
