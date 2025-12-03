# 树叶分类项目 (Leaf Classification)

一个基于深度学习的树叶图像分类系统，采用多模型集成的方法来实现高精度的树叶物种识别。

## 项目概述

本项目使用多个预训练的深度学习模型（ResNeXt、DenseNet、EfficientNetV2）构建集成分类器，可以将树叶图像分类到177个不同的树叶品种。项目支持单个模型训练、多模型融合、测试时增强(TTA)等高级功能。

## 主要特性

- **多模型架构**：集成了3个最先进的计算机视觉模型
  - ResNeXt-50
  - DenseNet-121
  - EfficientNetV2-S

- **灵活的模型配置**：支持选择性地启用/禁用任何模型分支，便于进行消融实验

- **高级增强策略**：
  - 数据增强：水平翻转、垂直翻转、旋转、亮度对比度调整等
  - 测试时增强(TTA)：8x增强（D4对称变换）

- **集成推理**：
  - 支持多个模型的加权投票
  - 软投票和硬投票策略
  - 自动模型配置推导

- **完整的训练管道**：早停、学习率调度、多GPU支持

## 项目结构

```
├── src/                          # 源代码
│   ├── model.py                  # 模型定义 (LeafClassifier)
│   ├── dataset.py                # 数据加载和增强
│   ├── trainer.py                # 训练器和推理逻辑
│   ├── run.py                    # 主训练脚本
│   ├── inference_ensemble.py     # 集成推理脚本
│   └── utils.py                  # 工具函数
│
├── egs/                          # 配置文件
│   ├── baseline.yaml             # 基础配置
│   ├── baseline_new.yaml         # 新的基础配置
│   └── label_smoothing.yaml      # 标签平滑配置
│
├── input/                        # 输入数据
│   ├── train.csv                 # 训练集元数据
│   ├── test.csv                  # 测试集元数据
│   └── label_encoder.npy         # 标签编码器
│
├── scripts/                      # 脚本
│   ├── run_experiments.sh        # 批量实验脚本
│   └── run_ablation.sh           # 消融实验脚本
│
├── output/                       # 输出结果
│   └── submission_*.csv          # 提交文件
│
└── logs/                         # 日志文件
    └── log_*.txt                 # 训练日志
```

## 安装

### 依赖项
- Python >= 3.8
- PyTorch >= 1.9
- torchvision
- timm (PyTorch Image Models)
- albumentations
- pandas
- numpy
- scikit-learn
- pyyaml

## 使用指南

### 1. 基础训练

```bash
# 使用默认配置训练
python src/run.py --config egs/baseline.yaml

# 指定学习率
python src/run.py --config egs/baseline.yaml --lr 0.0004

# 为输出文件添加标签
python src/run.py --config egs/baseline.yaml --tag "my_experiment"
```

### 2. 消融实验

禁用特定模型分支进行消融研究：

```bash
# 仅使用 ResNeXt
python src/run.py --config egs/baseline.yaml --no-densenet --no-efficientnet --tag "resnext_only"

# 仅使用 DenseNet
python src/run.py --config egs/baseline.yaml --no-resnext --no-efficientnet --tag "densenet_only"

# 仅使用 EfficientNet
python src/run.py --config egs/baseline.yaml --no-resnext --no-densenet --tag "efficientnet_only"
```

### 3. 批量实验

```bash
# 运行学习率实验
bash scripts/run_experiments.sh

# 运行消融实验
bash scripts/run_ablation.sh
```

### 4. 集成推理

```bash
# 使用多个模型进行推理
python src/inference_ensemble.py \
  --config egs/baseline.yaml \
  --checkpoints models/best_model_resnext_only.pth models/best_model_densenet_only.pth models/best_model_efficientnet_only.pth \
  --output submission_ensemble.csv

# 启用测试时增强
python src/inference_ensemble.py \
  --config egs/baseline.yaml \
  --checkpoints models/best_model.pth \
  --output submission_tta_8x.csv \
  --tta
```

### 5. 使用加权集成

```bash
# 为不同模型分支指定权重
python src/run.py --config egs/baseline.yaml --weights 0.3 0.4 0.3
```

## 配置文件说明

配置文件采用 YAML 格式，主要参数包括：

```yaml
experiment:
  seed: 3407                    # 随机种子
  num_epochs: 30                # 训练轮数
  output_dir: "output"          # 输出目录
  model_dir: "models"           # 模型保存目录

data:
  train_csv: "input/train.csv"  # 训练集CSV
  test_csv: "input/test.csv"    # 测试集CSV
  image_root: "."               # 图像根目录
  img_size: 320                 # 图像大小
  num_workers: 8                # 数据加载工作进程数
  batch_size: 40                # 批大小
  num_classes: 177              # 类别数

model:
  use_resnext: true             # 启用 ResNeXt
  use_densenet: true            # 启用 DenseNet
  use_efficientnet: true        # 启用 EfficientNet

training:
  learning_rate: 0.0004         # 学习率
  weight_decay: 0.0             # 权重衰减
  scheduler_gamma: 0.95         # 学习率调度系数
```

## 训练细节

### 数据增强策略

**训练集增强：**
- 随机水平翻转 (p=0.5)
- 随机垂直翻转 (p=0.5)
- 随机旋转 ±180° (p=0.7)
- 随机亮度/对比度调整
- 移位、缩放、旋转组合 (p=0.5)
- ImageNet 标准化

**测试集处理：**
- 中心裁剪和缩放
- ImageNet 标准化

### 训练策略

- **优化器**：Adam
- **学习率调度**：指数衰减 (γ=0.95)
- **损失函数**：交叉熵损失
- **早停**：3个epoch无改进时停止
- **改进阈值**：0.002

### 多模型融合

该项目的核心创新是多模型融合：
1. **训练阶段**：每个模型分支独立计算损失，总损失为所有分支损失之和
2. **推理阶段**：
   - 对所有启用的分支的logits进行平均（软投票）
   - 可以使用自定义权重进行加权平均
   - 取argmax得到最终预测

## 结果

项目在177分类的树叶数据集上取得了良好的性能。提供的模型检查点和提交文件包括：

- 单个模型提交：ResNeXt、DenseNet、EfficientNet
- 多模型集成提交：各种组合的集成结果
- TTA增强提交：使用8x测试时增强

详见 `output/` 目录。

## 输出文件

- **模型检查点** (`models/best_model_*.pth`)：保存的最佳模型权重
- **提交文件** (`output/submission_*.csv`)：包含预测标签的CSV文件
- **日志文件** (`logs/log_*.txt`)：训练过程的详细日志

## 高级用法

### 自定义配置

创建新的配置文件 `egs/custom.yaml`，然后运行：

```bash
python src/run.py --config egs/custom.yaml
```

### 多GPU训练

项目自动支持多GPU（通过 DataParallel），无需额外配置。

### 恢复训练

可以加载已保存的模型权重进行继续训练或推理（通过修改代码中的加载逻辑）。

## 参考论文

- ResNeXt: [Aggregated Residual Transformations for Deep Neural Networks](https://arxiv.org/abs/1611.05431)
- DenseNet: [Densely Connected Convolutional Networks](https://arxiv.org/abs/1608.06993)
- EfficientNetV2: [EfficientNetV2: Smaller Models and Faster Training](https://arxiv.org/abs/2104.00298)
