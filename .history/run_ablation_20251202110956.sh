#!/bin/bash

BEST_LR=0.0004

echo "Starting Ablation Study with LR=$BEST_LR"


# 3. Only DenseNet
echo "Running DenseNet only..."
python run.py --config egs/baseline.yaml --lr $BEST_LR --no-resnext --no-vit --tag "densenet_only" > logs/log_densenet_only.txt 2>&1

echo "Ablation Study Completed."
