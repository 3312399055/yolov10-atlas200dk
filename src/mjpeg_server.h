#ifndef MJPEG_SERVER_H
#define MJPEG_SERVER_H

#include <string>
#include <vector>
#include <thread>
#include <mutex>
#include <atomic>
#include <opencv2/opencv.hpp>

// ============================================================
// 简易 MJPEG HTTP 服务器
// 多客户端支持, VLC 可直接播放 http://<ip>:<port>/
// ============================================================
class MjpegServer {
public:
    MjpegServer(int port = 8080);
    ~MjpegServer();

    // 启动服务器 (后台线程)
    bool Start();

    // 停止服务器
    void Stop();

    // 更新当前帧 (JPEG 编码的 vector<uchar>)
    void UpdateFrame(const cv::Mat& frame, int quality = 80);

    // 是否在运行
    bool Running() const { return running_.load(); }

    // 获取推流 URL
    std::string Url(const std::string& host = "0.0.0.0") const {
        return "http://" + host + ":" + std::to_string(port_) + "/";
    }

private:
    void ServerLoop();
    void ClientHandler(int client_fd);
    void SendMjpegHeader(int client_fd);
    void SendFrame(int client_fd);

    int  port_;
    int  server_fd_;

    std::atomic<bool> running_;
    std::thread server_thread_;

    // 帧缓冲
    mutable std::mutex frame_mutex_;
    std::vector<uchar> jpeg_buffer_;

    // 客户端列表
    std::mutex clients_mutex_;
    std::vector<std::thread> client_threads_;
};

#endif // MJPEG_SERVER_H
