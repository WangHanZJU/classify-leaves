# 树叶分类深度学习系统 - 项目报告

**作者**: 汪涵 
**学号**：3230100391 
**日期**: 2025年12月3日  

---

## 实验环境
- 操作系统：Ubuntu 20.04.4 
- Python 版本：3.8.20
- PyTorch 版本：2.1.0+cu118
- CUDA 版本：11.8

## 模型架构

### 整体架构

```
输入图像 (320×320)
    ↓
LeafClassifier (多分支架构)
    ├── ResNeXt-50 (group convolution)
    ├── DenseNet-121 (dense connections)
    └── EfficientNetV2-S (mobile-friendly)
    ↓
融合（平均 or 加权平均）
    ↓
输出预测 (177 classes)
```

### 核心模型选择

#### 1. **ResNeXt-50**
- **原理**：增强的残差网络，使用分组卷积
- **优势**：更好的特征表示能力，相比ResNet50有显著性能提升
- **参数量**：~25M
- **应用**：通用的CNN骨干网络

#### 2. **DenseNet-121**
- **原理**：稠密连接网络，每层与前面所有层相连
- **优势**：特征重用，梯度流通便利，参数效率高
- **参数量**：~7M
- **应用**：轻量级但高效的特征提取

#### 3. **EfficientNetV2-S**
- **原理**：自动化神经网络设计，改进的缩放策略
- **优势**：最佳的速度-精度权衡，移动友好
- **参数量**：~21M
- **应用**：效率和性能的平衡

### 多模型融合策略

#### **硬投票 vs 软投票**
项目采用**软投票**（logit平均）：
$$\text{Prediction} = \arg\max(\text{mean}(logits_1, logits_2, logits_3))$$

#### **加权融合**
支持自定义权重的加权平均：
$$\text{Prediction} = \arg\max(\sum_{i=1}^{n} w_i \cdot logits_i)$$

其中 $\sum w_i = 1$

### 优点分析

| 模型 | 优势 | 劣势 |
|------|------|------|
| ResNeXt | CNN经典优秀架构 | 感受野有限 |
| DenseNet | 参数高效，梯度流好 | 内存占用大 |
| EfficientNetV2 | 速度快，性能好 | 较新，验证不够充分 |

**融合优势**：
- 互补性：不同架构捕捉不同特征
- 鲁棒性：减少单一模型的偏差
- 集成效应：一般比单个模型性能更优

---

## 技术实现

### 数据处理

#### 1. **数据加载** (`dataset.py`)
```python
class LeaveDataset(Dataset):
    - 支持绝对/相对路径处理
    - 自动BGR→RGB转换
    - 灵活的transform管道
    - 训练/测试模式切换
```

#### 2. **数据增强** (`get_transforms`)

**训练数据增强**：
- 随机水平翻转 (p=0.5)
- 随机垂直翻转 (p=0.5)  
- 随机旋转 ±180° (p=0.7)
- 随机亮度/对比度调整
- 移位、缩放、旋转组合 (p=0.5)
- ImageNet标准化 (mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])

**测试数据处理**：
- 直接缩放到 320×320
- ImageNet标准化
- **无随机增强**（保证确定性）

#### 3. **标签编码**
```python
label_encoder = LabelEncoder()
train_df['label'] = label_encoder.fit_transform(train_df['label'])
np.save("label_encoder.npy", label_encoder.classes_)
```
将字符标签编码为 0-176 的整数

### 训练流程

#### 1. **优化器与调度**
```python
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.0004,  # 可配置
    weight_decay=0.0
)
scheduler = ExponentialLR(optimizer, gamma=0.95)
```

#### 2. **损失函数**
```python
criterion = nn.CrossEntropyLoss()
# 多分支损失：求和
loss = sum(criterion(out, labels) for out in outputs)
```

#### 3. **早停机制**
- 基于训练准确率监控
- 改进阈值：0.002
- 耐心值：3 epochs
- 当3个连续epoch无改进时停止训练

#### 4. **多GPU支持**
```python
if torch.cuda.device_count() > 1:
    model = nn.DataParallel(model)
```

### 推理流程

#### 1. **集成推理** (`inference_ensemble.py`)
支持多个检查点的集成预测和TTA

#### 2. **测试时增强 (TTA)**
8x增强（D4对称群）：
1. 原图
2. 水平翻转
3. 垂直翻转
4. 180°旋转
5. 90°旋转
6. 270°旋转
7. 90°旋转+水平翻转
8. 270°旋转+水平翻转

预测 = mean(pred_original, pred_h_flip, pred_v_flip, ...)

---

## 实验设计

### 实验1：学习率调优

**目的**：找到最优的初始学习率

**设置**：
- 配置：baseline.yaml
- 学习率范围：0.0002, 0.0003, 0.0004, 0.0005, 0.0008, 0.0010
- 其他参数固定

**执行**：
```bash
bash scripts/run_experiments.sh
```

**日志文件**：`logs/log_lr*.txt`

**结果输出**：`output/submission_lr*.csv`
![alt text](image.png)
发现最佳学习率约为0.0004，后续采用此值进行训练。

### 实验2：消融研究

**目的**：分析每个模型分支的贡献

**设计**：训练单个模型或模型组合

| 配置 | ResNeXt | DenseNet | EfficientNet | 文件标签 |
|------|---------|----------|--------------|---------|
| A | ✓ | ✗ | ✗ | resnext_only |
| B | ✗ | ✓ | ✗ | densenet_only |
| C | ✗ | ✗ | ✓ | efficientnet_only |
| D (Baseline) | ✓ | ✓ | ✓ | - |

**执行**：
```bash
bash scripts/run_ablation.sh
```

**结果**：
![alt text](image-1.png)
![alt text](image-2.png)

发现各个模型作为单模型训练时性能均低于融合模型，融合提升约2-3%。

### 实验3：TTA

**目的**：探索TTA对性能的影响

**配置**：
- 启用/禁用TTA

**执行示例**：
```bash
python src/inference_ensemble.py \
  --checkpoints models/best_model_resnext_only.pth \
                models/best_model_densenet_only.pth \
                models/best_model_efficientnet_only.pth \
  --output submission_ensemble_3model.csv

python src/inference_ensemble.py \
  --checkpoints models/best_model.pth \
  --output submission_tta_8x.csv \
  --tta
```
![alt text](image-2.png)
![alt text](image-3.png)
发现采用TTA策略后性能提升了约0.15%
