#!/bin/bash
# ============================================================
# ONNX → OM 模型转换脚本 (在 Atlas 200 DK 板端执行)
#
# 用法:
#   chmod +x convert_model.sh
#   ./convert_model.sh <your_model.onnx>
#
# 示例:
#   ./convert_model.sh model/best.onnx
# ============================================================

set -e

# ---- 环境配置 ----
source /usr/local/Ascend/ascend-toolkit/set_env.sh

# ---- 参数 ----
ONNX_PATH="${1:-model/best.onnx}"
OUTPUT_DIR="model"
OUTPUT_NAME="best"

if [ ! -f "$ONNX_PATH" ]; then
    echo "[ERROR] ONNX 文件不存在: $ONNX_PATH"
    echo "  请先把 .onnx 文件传到 model/ 目录下"
    exit 1
fi

echo "=========================================="
echo "  ATC 模型转换"
echo "  输入:  $ONNX_PATH"
echo "  输出:  ${OUTPUT_DIR}/${OUTPUT_NAME}.om"
echo "=========================================="

# ---- ATC 转换 ----
atc \
    --model="$ONNX_PATH" \
    --framework=5 \
    --output="${OUTPUT_DIR}/${OUTPUT_NAME}" \
    --input_format=NCHW \
    --input_shape="images:1,3,640,640" \
    --output_type=FP32 \
    --soc_version=Ascend310B4 \
    --precision_mode=allow_fp32_to_fp16 \
    --log=info

echo ""
echo "=========================================="
echo "  转换完成!"
echo "  OM 模型: ${OUTPUT_DIR}/${OUTPUT_NAME}.om"
echo ""
echo "  文件大小:"
ls -lh "${OUTPUT_DIR}/${OUTPUT_NAME}.om" 2>/dev/null || \
    ls -lh "${OUTPUT_NAME}.om"
echo "=========================================="
