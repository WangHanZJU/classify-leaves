#!/bin/bash

# 定义学习率数组
lrs=(0.0008 0.0005 0.0010)

# 确保输出目录存在
mkdir -p logs

for lr in "${lrs[@]}"; do
    echo "Starting training with learning rate: $lr"
    
    # 构造标签
    tag="lr${lr}"
    
    # 运行 python 脚本
    # --lr 覆盖配置中的学习率
    # --tag 用于生成文件名后缀
    # > logs/log_${tag}.txt 2>&1 将标准输出和错误输出重定向到日志文件
    python run.py --config egs/baseline.yaml --lr $lr --tag $tag > "logs/log_${tag}.txt" 2>&1
    
    echo "Finished training for lr=$lr. Log saved to logs/log_${tag}.txt"
done

echo "All experiments completed."
