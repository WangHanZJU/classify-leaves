import torch
import torch.nn as nn
from torchvision import models
import timm

class LeafClassifier(nn.Module):
    def __init__(self, num_classes, img_size=224):
        super(LeafClassifier, self).__init__()
        # Load pre-trained models
        self.resnext = models.resnext50_32x4d(pretrained=True)
        self.transformer = timm.create_model('vit_base_patch16_224', pretrained=True, img_size=img_size)
        self.densenet = models.densenet121(pretrained=True)
        
        # Modify the final layers
        self.resnext.fc = nn.Linear(self.resnext.fc.in_features, num_classes)
        self.densenet.classifier = nn.Linear(self.densenet.classifier.in_features, num_classes)
        self.transformer.head = nn.Linear(self.transformer.head.in_features, num_classes)

    def forward(self, x):
        resnext_out = self.resnext(x)
        densenet_out = self.densenet(x)
        transformer_out = self.transformer(x)
        
        return resnext_out, densenet_out, transformer_out
