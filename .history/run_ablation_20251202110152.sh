#!/bin/bash

# 假设您已经找到了最优 LR，例如 0.0004
BEST_LR=0.0004

echo "Starting Ablation Study with LR=$BEST_LR"

# 1. Only ResNeXt
echo "Running ResNeXt only..."
python run.py --config egs/baseline.yaml --lr $BEST_LR --no-vit --no-densenet --tag "resnext_only" > logs/log_resnext_only.txt 2>&1

# 2. Only ViT
echo "Running ViT only..."
python run.py --config egs/baseline.yaml --lr $BEST_LR --no-resnext --no-densenet --tag "vit_only" > logs/log_vit_only.txt 2>&1

# 3. Only DenseNet
echo "Running DenseNet only..."
python run.py --config egs/baseline.yaml --lr $BEST_LR --no-resnext --no-vit --tag "densenet_only" > logs/log_densenet_only.txt 2>&1

echo "Ablation Study Completed."
