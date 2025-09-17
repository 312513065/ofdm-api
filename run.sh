#!/bin/bash

# 預設設定
stage=0                 # 從哪個階段開始
model="transformer"     # 預設模型

# 如果有傳入參數，更新 stage 和 model
if [ $# -ge 1 ]; then
  stage=$1
fi

if [ $# -ge 2 ]; then
  model=$2
fi

pt_file="trained_model_${model}.pt"
onnx_output="model_${model}"

# === Stage 1: 訓練模型 ===
if [ $stage -eq 1 ]; then
  echo "🔧 Stage 1: Training model [$model]..."
  python run_training.py --model "$model"
fi


# === Stage 2: 轉換 ONNX & FP16 ===
if [ $stage -eq 2 ]; then
  echo "🔄 Stage 2: Converting [$pt_file] to ONNX and FP16..."
  python convert_to_onnx_fp32_fp16.py --pt_path "$pt_file" --model "$model" --output_prefix "$onnx_output"
fi

# === Stage 3: 測試模型 ===
if [ $stage -eq 3 ]; then
  echo "📊 Stage 2: Evaluating model [$model]..."
  python auto_eval.py --model "$model"
fi