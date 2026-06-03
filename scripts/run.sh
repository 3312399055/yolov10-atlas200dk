#!/bin/bash
# ============================================================
# 一键编译 & 运行 — Atlas 200 DK 板端
#
# 用法:
#   chmod +x run.sh
#   ./run.sh build     # 编译
#   ./run.sh run       # 运行 (编译 + 执行)
#   ./run.sh camera    # 查看可用摄像头
# ============================================================

set -e

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
BUILD_DIR="$PROJECT_DIR/build"

# 环境变量
source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || true

case "${1:-run}" in

# ============================================================
# 列出摄像头设备
# ============================================================
camera)
    echo "=========================================="
    echo "  可用摄像头设备:"
    echo "=========================================="
    ls -la /dev/video* 2>/dev/null || echo "  未找到 /dev/video* 设备"
    echo ""
    echo "USB 设备:"
    lsusb 2>/dev/null || echo "  lsusb 未安装"
    ;;

# ============================================================
# 编译
# ============================================================
build)
    echo "[BUILD] 编译 yolov10_camera..."

    # 检查 OpenCV (优先 pkg-config, 再查 mxVision 自带)
    OPENCV_FOUND=false
    if pkg-config --exists opencv4 2>/dev/null || pkg-config --exists opencv 2>/dev/null; then
        OPENCV_FOUND=true
    elif [ -d "/usr/local/Ascend/mxVision-5.0.RC3/opensource/include/opencv4" ]; then
        echo "[INFO] 使用 mxVision 自带的 OpenCV"
        OPENCV_FOUND=true
    elif [ -d "/usr/local/Ascend/mxVision/opensource/include/opencv4" ]; then
        echo "[INFO] 使用 mxVision 自带的 OpenCV"
        OPENCV_FOUND=true
    fi
    if [ "$OPENCV_FOUND" = false ]; then
        echo "[ERROR] 找不到 OpenCV"
        echo "  请安装: sudo apt install libopencv-dev"
        echo "  或检查 mxVision OpenCV 路径"
        exit 1
    fi

    # 检查 acllite (CMakeLists.txt 用 samples 路径)
    ACLLITE_OK=false
    for d in "/usr/local/samples/cplusplus/common/acllite" \
             "/usr/local/Ascend/thirdpart/aarch64/acllite"; do
        if [ -d "$d/include" ]; then
            ACLLITE_OK=true
            break
        fi
    done
    if [ "$ACLLITE_OK" = false ]; then
        echo "[ERROR] acllite 目录不存在"
        echo "  请从 Ascend/samples 仓库复制 acllite 到:"
        echo "    /usr/local/samples/cplusplus/common/acllite"
        exit 1
    fi

    mkdir -p "$BUILD_DIR"
    cd "$BUILD_DIR"

    cmake "$PROJECT_DIR" \
        -DCMAKE_BUILD_TYPE=Release

    make -j$(nproc)

    echo ""
    echo "[BUILD] 编译完成 -> $BUILD_DIR/yolov10_camera"
    ;;

# ============================================================
# 编译 & 运行
# ============================================================
run)
    # 先检查 .om 模型
    if [ ! -f "$PROJECT_DIR/model/best.om" ]; then
        echo "[ERROR] 模型文件不存在: $PROJECT_DIR/model/best.om"
        echo "  请先执行:  ./scripts/convert_model.sh <your_model.onnx>"
        exit 1
    fi

    # 编译
    bash "$0" build

    # 检查摄像头
    if [ ! -e /dev/video0 ]; then
        echo "[WARN] /dev/video0 不存在, 请确认摄像头已连接"
    fi

    # 运行
    echo ""
    echo "[RUN] 启动检测程序..."
    echo "  VLC 播放地址: http://<BOARD_IP>:8080/"
    echo "  按 Ctrl+C 退出"
    echo ""

    cd "$PROJECT_DIR"
    "$BUILD_DIR/yolov10_camera"
    ;;

# ============================================================
# 清理
# ============================================================
clean)
    echo "[CLEAN] 清理编译产物..."
    rm -rf "$BUILD_DIR"
    echo "  完成"
    ;;

*)
    echo "用法: $0 {build|run|camera|clean}"
    echo ""
    echo "  build   — 编译项目"
    echo "  run     — 编译并运行 (默认)"
    echo "  camera  — 查看可用摄像头"
    echo "  clean   — 清理编译产物"
    exit 1
    ;;

esac
