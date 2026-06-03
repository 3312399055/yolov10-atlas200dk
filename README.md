# YOLOv10 实时检测 + VLC 推流 — Atlas 200 DK (C++)

## 项目概述

| 项目 | 说明 |
|------|------|
| 芯片 | Ascend 310 (Atlas 200 DK) |
| 摄像头 | USB Camera `/dev/video0` |
| 模型 | YOLOv10 (1类: helicopter), 输入 640x640 |
| 推流 | MJPEG HTTP → VLC 播放 |
| 语言 | C++ (acllite + ACL) |

---

## 文件结构

```
yolov10_c_vlc/
├── CMakeLists.txt                 # CMake 编译配置
├── README.md                      # 本文档
├── .gitignore
├── model/                         # 模型文件目录
│   └── best.onnx                  # ONNX 模型 (需自行放入)
│   └── best.om                    # ATC 转换后的离线模型
├── scripts/
│   ├── convert_model.sh           # ONNX → OM 转换脚本
│   └── run.sh                     # 一键编译 & 运行
└── src/
    ├── main.cpp                   # 主程序: 采集 → 推理 → 推流
    ├── yolov10_detector.h         # 检测器类声明
    ├── yolov10_detector.cpp       # 检测器实现 (预/推理/后处理)
    ├── mjpeg_server.h             # MJPEG 推流服务器声明
    └── mjpeg_server.cpp           # MJPEG 推流服务器实现
```

---

## 数据流

```
Camera 采集 → 预处理 (letterbox+BGR2RGB+归一化) → NPU 推理 (.om 模型) → 后处理 (坐标还原+画框) → MJPEG 推流
   main.cpp        yolov10_detector.cpp              yolov10_detector.cpp       main.cpp + mjpeg_server.cpp
```

---

## 部署步骤

### 1. 传输文件到板端

```bash
scp -r ./yolov10_c_vlc/ HwHiAiUser@<BOARD_IP>:~/samples/notebooks/
```

### 2. 转换模型

```bash
ssh HwHiAiUser@<BOARD_IP>
cd ~/samples/notebooks/yolov10_c_vlc
chmod +x scripts/convert_model.sh
./scripts/convert_model.sh model/best.onnx
# 输出: model/best.om
```

### 3. 编译 & 运行

```bash
chmod +x scripts/run.sh
./scripts/run.sh run
```

### 4. VLC 播放

PC 上打开 VLC → 媒体 → 打开网络串流 → `http://<BOARD_IP>:8080/`

---

## YOLOv10 模型信息

| 参数 | 值 |
|------|-----|
| 基础模型 | YOLOv10 (ultralytics) |
| 类别数 | **1** (helicopter) |
| 输入尺寸 | 640 x 640 |
| 输出格式 | NMS-Free, [1, 300, 6] |
| 导出命令 | `yolo export model=best.pt format=onnx imgsz=640,640 opset=12` |

---

## 常见问题

| 问题 | 解决方法 |
|------|---------|
| `cannot open camera` | `ls /dev/video*` 查设备; 可能需要 `sudo chmod 666 /dev/video0` |
| `libascendcl.so not found` | 先执行 `source /usr/local/Ascend/ascend-toolkit/set_env.sh` |
| VLC 连不上 | 检查板端 IP 是否正确, `ifconfig` 查看 |
| 模型输出全是空的 | 降低 `CONF_THRESH` 试试 |
| MJPEG 画面卡顿 | 降低 `CAMERA_W/CAMERA_H` 或 `JPEG_QUALITY` |
