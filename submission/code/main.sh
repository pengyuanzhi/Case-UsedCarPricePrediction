#!/bin/bash
# 极致优化版主入口脚本 - Shell版本
# 用于Linux/macOS系统

echo "========================================"
echo "Used Car Price Prediction - Advanced"
echo "Target: MAE 380-420"
echo "========================================"
echo ""

# 检查Python
if ! command -v python &> /dev/null
then
    echo "Error: Python is not installed"
    exit 1
fi

echo "Python found: $(python --version)"
echo ""

# 运行主程序
python main.py

# 检查运行结果
if [ $? -eq 0 ]; then
    echo ""
    echo "========================================"
    echo "SUCCESS!"
    echo "========================================"
    echo "Please submit: ../prediction_result/predictions.csv"
else
    echo ""
    echo "========================================"
    echo "FAILED!"
    echo "========================================"
    exit 1
fi
