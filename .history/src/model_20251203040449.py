import torch
import torch.nn as nn
from torchvision import models
import timm

class LeafClassifier(nn.Module):
    def __init__(self, num_classes, img_size=224, use_resnext=True, use_vit=True, use_densenet=True, use_efficientnet=True):
        super(LeafClassifier, self).__init__()
        self.use_resnext = use_resnext
        self.use_vit = use_vit
        self.use_densenet = use_densenet
        self.use_efficientnet = use_efficientnet
        
        # Load pre-trained models
        if self.use_resnext:
            self.resnext = models.resnext50_32x4d(pretrained=True)
            self.resnext.fc = nn.Linear(self.resnext.fc.in_features, num_classes)
            
        if self.use_vit:
            self.transformer = timm.create_model('vit_base_patch16_224', pretrained=True, img_size=img_size)
            self.transformer.head = nn.Linear(self.transformer.head.in_features, num_classes)
            
        if self.use_densenet:
            self.densenet = models.densenet121(pretrained=True)
            self.densenet.classifier = nn.Linear(self.densenet.classifier.in_features, num_classes)

        if self.use_efficientnet:
            # Using EfficientNetV2-S (Small) which is comparable to ResNet50 but better
            self.efficientnet = timm.create_model('tf_efficientnetv2_s', pretrained=True, num_classes=num_classes)

    def forward(self, x):
        outputs = []
        if self.use_resnext:
            outputs.append(self.resnext(x))
        if self.use_vit:
            outputs.append(self.transformer(x))
        if self.use_densenet:
            outputs.append(self.densenet(x))
        if self.use_efficientnet:
            outputs.append(self.efficientnet(x))
        
        return outputs
