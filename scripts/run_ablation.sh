#!/bin/bash

# 定义每个模型的最佳学习率
ResNeXt_LR=0.0004
DenseNet_LR=0.0004
VIT_LR=0.0004
EfficientNet_LR=0.0004

echo "Starting Ablation Study..."

# 1. Only ResNeXt
echo "Running ResNeXt only..."
# 禁用 vit, densenet, efficientnet
python run.py --config egs/baseline.yaml --lr $ResNeXt_LR --no-vit --no-densenet --no-efficientnet --tag "resnext_only" > logs/log_resnext_only.txt 2>&1

# 2. Only ViT
echo "Running ViT only..."
# 禁用 resnext, densenet, efficientnet
python run.py --config egs/baseline.yaml --lr $VIT_LR --no-resnext --no-densenet --no-efficientnet --tag "vit_only" > logs/log_vit_only.txt 2>&1

# 3. Only DenseNet
echo "Running DenseNet only..."
# 禁用 resnext, vit, efficientnet
python run.py --config egs/baseline.yaml --lr $DenseNet_LR --no-resnext --no-vit --no-efficientnet --tag "densenet_only" > logs/log_densenet_only.txt 2>&1

# 4. Only EfficientNet
echo "Running EfficientNet only..."
# 禁用 resnext, vit, densenet
python run.py --config egs/baseline.yaml --lr $EfficientNet_LR --no-resnext --no-vit --no-densenet --tag "efficientnet_only" > logs/log_efficientnet_only.txt 2>&1

echo "Ablation Study Completed."
