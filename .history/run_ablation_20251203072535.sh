#!/bin/bash

ResNeXt_LR=0.0004
DenseNet_LR=0.0004
VIT_LR=0.0004
EfficientNet_LR=0.0004

echo "Starting Ablation Study with LR=$BEST_LR"

# 1. Only ResNeXt
echo "Running ResNeXt only..."
python run.py --config egs/label_smoothing_cosbackfire.yaml --lr $ResNeXt_LR --no-vit --no-densenet --tag "resnext_only" > logs/log_resnext_only_cos_label.txt 2>&1

# 2. Only ViT
#echo "Running ViT only..."
#python run.py --config egs/label_smoothing_cosbackfire.yaml --lr 0.0004 --no-resnext --no-densenet --tag "vit_only" > logs/log_vit_only_lr_0.0004.txt 2>&1
#python run.py --config egs/label_smoothing_cosbackfire.yaml --lr 0.0003 --no-resnext --no-densenet --tag "vit_only" > logs/log_vit_only_lr_0.0003.txt 2>&1
#python run.py --config egs/label_smoothing_cosbackfire.yaml --lr 0.0005 --no-resnext --no-densenet --tag "vit_only" > logs/log_vit_only_lr_0.0005.txt 2>&1


# 3. Only DenseNet
echo "Running DenseNet only..."
python run.py --config egs/label_smoothing_cosbackfire.yaml --lr $DenseNet_LR --no-resnext --no-vit --tag "densenet_only" > logs/log_densenet_only_cos_label.txt 2>&1

# 4. Only EfficientNet
echo "Running EfficientNet only..."
python run.py --config egs/label_smoothing_cosbackfire.yaml --lr $EfficientNet_LR --no-resnext --no-vit --no-densenet --tag "efficientnet_only" > logs/log_efficientnet_only_cos_label.txt 2>&1
#echo "Ablation Study Completed."
