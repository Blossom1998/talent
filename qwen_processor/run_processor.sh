#!/bin/bash

# Qwen QA 处理器运行脚本

# 设置脚本遇到错误时退出
set -e

echo "=== Qwen QA 再处理程序启动 ==="

# 检查是否在正确的目录
if [ ! -d "Talent" ]; then
    echo "错误: 请在项目根目录运行此脚本"
    echo "当前目录: $(pwd)"
    exit 1
fi

# 设置默认参数
PROCESSING_TYPE="${QWEN_PROCESSING_TYPE:-quality_check}"
BATCH_SIZE="${QWEN_BATCH_SIZE:-10}"
MAX_WORKERS="${QWEN_MAX_WORKERS:-4}"

echo "处理类型: $PROCESSING_TYPE"
echo "批处理大小: $BATCH_SIZE"
echo "最大工作线程: $MAX_WORKERS"

# 检查必要的环境变量
if [ -z "$QWEN_API_BASE" ]; then
    echo "警告: 未设置 QWEN_API_BASE，使用默认值"
    export QWEN_API_BASE="http://192.168.32.11:7777/v1"
fi

if [ -z "$QWEN_MODEL_NAME" ]; then
    echo "警告: 未设置 QWEN_MODEL_NAME，使用默认值"
    export QWEN_MODEL_NAME="/data_tmp/xs/model/Qwen/Qwen3-32B"
fi

# 设置其他默认环境变量
export QWEN_API_KEY="${QWEN_API_KEY:-none}"
export QWEN_TEMPERATURE="${QWEN_TEMPERATURE:-0.3}"
export QWEN_MAX_TOKENS="${QWEN_MAX_TOKENS:-1000}"
export QWEN_OUTPUT_FORMAT="${QWEN_OUTPUT_FORMAT:-json}"

echo "Qwen API 地址: $QWEN_API_BASE"
echo "Qwen 模型: $QWEN_MODEL_NAME"

# 运行程序
echo "开始处理..."
python Talent/qwen_processor/main.py

echo "处理完成！"
echo "输出文件位置: Talent/qwen_processor/output/"