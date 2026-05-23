#!/bin/bash
# 一键安装依赖并运行演示与实验

echo "===== 安装依赖 ====="
pip install -r requirements.txt

echo "===== 运行演示程序 ====="
python demo.py

echo "===== 运行对比实验 ====="
python experiment.py

echo "===== 实验结果已保存到 experiment_results.csv ====="