/**
 * YOLOv10 实时检测 + MJPEG 推流 — Atlas 200 DK
 *
 * 双线程流水线:
 *   Thread A: 摄像头采集 → raw_queue
 *   Thread B: 预处理 → NPU推理 → 后处理 → 画框 → JPEG编码 → MJPEG推流
 *
 * ACL 资源在 Thread B 中初始化和使用, 避免跨线程 context 问题.
 *
 * VLC: http://<BOARD_IP>:8080/
 */

#include "yolov10_detector.h"
#include "mjpeg_server.h"

#include <cstdio>
#include <cstdlib>
#include <csignal>
#include <unistd.h>
#include <chrono>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <queue>

static bool g_running = true;
static void sigint_handler(int) {
    printf("\n[INFO] 收到退出信号...\n");
    g_running = false;
}

// ---- 配置 ----
const char*  MODEL_PATH   = "./model/best.om";
const int    INPUT_W      = 640;
const int    INPUT_H      = 640;
const float  CONF_THRESH  = 0.9f;
const int    CAMERA_ID    = 0;
const int    CAMERA_W     = 640;
const int    CAMERA_H     = 480;
const int    MJPEG_PORT   = 8080;
const int    JPEG_QUALITY = 40;
const std::vector<std::string> CLASS_NAMES = {"helicopter"};

// ---- 线程安全队列 ----
template<typename T>
class Pipe {
    std::queue<T> q_;
    std::mutex mtx_;
    std::condition_variable cv_;
    size_t max_sz_;
public:
    explicit Pipe(size_t max_sz = 2) : max_sz_(max_sz) {}
    void push(T item) {
        std::unique_lock<std::mutex> lk(mtx_);
        cv_.wait(lk, [this]{ return q_.size() < max_sz_; });
        q_.push(std::move(item));
        cv_.notify_one();
    }
    T pop() {
        std::unique_lock<std::mutex> lk(mtx_);
        cv_.wait(lk, [this]{ return !q_.empty(); });
        T item = std::move(q_.front());
        q_.pop();
        cv_.notify_one();
        return item;
    }
    bool try_pop(T& item, int timeout_ms = 100) {
        std::unique_lock<std::mutex> lk(mtx_);
        if (!cv_.wait_for(lk, std::chrono::milliseconds(timeout_ms),
                          [this]{ return !q_.empty(); }))
            return false;
        item = std::move(q_.front());
        q_.pop();
        cv_.notify_one();
        return true;
    }
};

// ============================================================
// 线程 A: 摄像头采集 (在采集中开摄像头, 避免跨线程 V4L2 问题)
// ============================================================
void CaptureThread(int cam_id, Pipe<cv::Mat>* raw_q) {
    cv::VideoCapture cap(cam_id);
    if (!cap.isOpened()) {
        fprintf(stderr, "[Capture] 无法打开摄像头\n");
        g_running = false;
        return;
    }
    printf("  [Capture] 摄像头已打开, 采集线程运行中\n");

    cv::Mat frame;
    int fc = 0;
    double acc_cap = 0;
    while (g_running) {
        auto t0 = std::chrono::steady_clock::now();
        if (!cap.read(frame) || frame.empty()) {
            usleep(5000);
            continue;
        }
        auto t1 = std::chrono::steady_clock::now();
        acc_cap += std::chrono::duration<double>(t1 - t0).count();
        fc++;

        raw_q->push(frame.clone());

        if (fc % 30 == 0) {
            printf("  [Capture] read:%.1fms (%.1f FPS)\n",
                   acc_cap * 1000 / 30, 30.0 / acc_cap);
            acc_cap = 0;
        }
    }
    printf("[Capture] 退出\n");
}

// ============================================================
int main(int argc, char** argv) {
    signal(SIGINT,  sigint_handler);
    signal(SIGTERM, sigint_handler);

    printf("==========================================================\n");
    printf("  YOLOv10 实时检测 (双线程流水线)\n");
    printf("  VLC: http://0.0.0.0:%d/\n", MJPEG_PORT);
    printf("==========================================================\n\n");

    // ---- 1. MJPEG 服务器 ----
    printf("[1/3] 启动 MJPEG 服务器...\n");
    MjpegServer server(MJPEG_PORT);
    if (!server.Start()) return 1;
    printf("      %s\n\n", server.Url().c_str());

    // ---- 2. 启动采集线程 (摄像头在线程内打开) ----
    printf("[2/3] 启动采集线程...\n");
    Pipe<cv::Mat> raw_q(5);
    std::thread cap_th(CaptureThread, CAMERA_ID, &raw_q);
    usleep(500000);  // 等待摄像头初始化

    // ---- 3. 主线程做推理+编码 (串行但和采集并发) ----
    printf("[3/3] 主线程: 推理 + 编码 (按 Ctrl+C 退出)\n");
    printf("----------------------------------------------------------\n");

    // 模型在主线程初始化 (ACL context 正确)
    Yolov10Detector detector(MODEL_PATH, INPUT_W, INPUT_H,
                             CONF_THRESH, CLASS_NAMES);
    if (!detector.Init()) { g_running = false; cap_th.join(); return 1; }

    int    frame_count = 0;
    double fps_display = 0.0;
    int    fps_counter = 0;
    auto   fps_t0 = std::chrono::steady_clock::now();
    auto   t_start = fps_t0;

    while (g_running) {
        // ---- 从队列取采集好的帧 ----
        cv::Mat frame;
        if (!raw_q.try_pop(frame, 50))
            continue;

        auto t0 = std::chrono::steady_clock::now();

        // ---- 预处理 ----
        auto meta = detector.Preprocess(frame);
        auto t1 = std::chrono::steady_clock::now();

        // ---- NPU 推理 ----
        auto out = detector.Infer(meta);
        auto t2 = std::chrono::steady_clock::now();

        // ---- 后处理 + 画框 ----
        auto dets = detector.Postprocess(out, meta);
        detector.DrawBoxes(frame, dets);
        auto t3 = std::chrono::steady_clock::now();

        // ---- FPS 文字 ----
        char info[64];
        snprintf(info, sizeof(info), "FPS: %.1f | Det: %zu", fps_display, dets.size());
        cv::putText(frame, info, cv::Point(10, 30),
                    cv::FONT_HERSHEY_SIMPLEX, 0.7,
                    cv::Scalar(0, 255, 0), 2);

        // ---- JPEG 编码 + 推流 ----
        server.UpdateFrame(frame, JPEG_QUALITY);
        auto t4 = std::chrono::steady_clock::now();

        // ---- 统计 ----
        frame_count++;
        fps_counter++;
        auto now = std::chrono::steady_clock::now();
        auto elapsed = std::chrono::duration<double>(now - fps_t0).count();
        if (elapsed >= 1.0) {
            fps_display = fps_counter / elapsed;
            fps_counter = 0;
            fps_t0 = now;
        }

        // ---- 每30帧打印 ----
        static double acc_prep = 0, acc_infer = 0, acc_post = 0, acc_enc = 0;
        acc_prep  += std::chrono::duration<double>(t1 - t0).count();
        acc_infer += std::chrono::duration<double>(t2 - t1).count();
        acc_post  += std::chrono::duration<double>(t3 - t2).count();
        acc_enc   += std::chrono::duration<double>(t4 - t3).count();

        if (frame_count % 30 == 0) {
            printf("  Frame:%6d | FPS:%5.1f | prep:%.1f infer:%.1f post:%.1f enc:%.1f ms | det:%zu\n",
                   frame_count, fps_display,
                   acc_prep*1000/30, acc_infer*1000/30,
                   acc_post*1000/30, acc_enc*1000/30,
                   dets.size());
            if (!dets.empty()) {
                for (auto& d : dets)
                    printf("    %s conf=%.2f bbox=[%d,%d,%d,%d]\n",
                           d.class_name.c_str(), d.confidence,
                           d.bbox.x, d.bbox.y, d.bbox.width, d.bbox.height);
            }
            acc_prep = acc_infer = acc_post = acc_enc = 0;
        }
    }

    // ---- 清理 ----
    cap_th.join();
    server.Stop();
    detector.Release();
    printf("[INFO] 程序退出\n");
    return 0;
}
