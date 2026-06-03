#include "mjpeg_server.h"

#include <cstdio>
#include <cstring>
#include <cerrno>
#include <unistd.h>
#include <sys/socket.h>
#include <sys/select.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <arpa/inet.h>
#include <fcntl.h>
#include <signal.h>

// 忽略 SIGPIPE (客户端断开时 write 会返回 EPIPE 而不是 crash)
static bool sigpipe_ignored = []() {
    signal(SIGPIPE, SIG_IGN);
    return true;
}();

// ============================================================
// 构造 / 析构
// ============================================================
MjpegServer::MjpegServer(int port)
    : port_(port)
    , server_fd_(-1)
    , running_(false)
{}

MjpegServer::~MjpegServer() {
    Stop();
}

// ============================================================
// 启动
// ============================================================
bool MjpegServer::Start() {
    if (running_.load()) return true;

    server_fd_ = socket(AF_INET, SOCK_STREAM, 0);
    if (server_fd_ < 0) {
        perror("[MJPEG] socket");
        return false;
    }

    // 端口复用
    int opt = 1;
    setsockopt(server_fd_, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    struct sockaddr_in addr;
    std::memset(&addr, 0, sizeof(addr));
    addr.sin_family      = AF_INET;
    addr.sin_addr.s_addr = INADDR_ANY;
    addr.sin_port        = htons(port_);

    if (bind(server_fd_, (struct sockaddr*)&addr, sizeof(addr)) < 0) {
        perror("[MJPEG] bind");
        close(server_fd_);
        server_fd_ = -1;
        return false;
    }

    if (listen(server_fd_, 5) < 0) {
        perror("[MJPEG] listen");
        close(server_fd_);
        server_fd_ = -1;
        return false;
    }

    running_.store(true);
    server_thread_ = std::thread(&MjpegServer::ServerLoop, this);

    printf("[MJPEG] Server started on port %d\n", port_);
    printf("[MJPEG] VLC: 媒体 → 打开网络串流 → %s\n", Url().c_str());
    return true;
}

void MjpegServer::Stop() {
    running_.store(false);

    // 关闭 server socket 以解除 accept 阻塞
    if (server_fd_ >= 0) {
        shutdown(server_fd_, SHUT_RDWR);
        close(server_fd_);
        server_fd_ = -1;
    }

    if (server_thread_.joinable()) {
        server_thread_.join();
    }

    // 等待所有客户端线程结束
    {
        std::lock_guard<std::mutex> lock(clients_mutex_);
        // client_threads_ 中线程在 ClientHandler 结束后自动分离
    }

    printf("[MJPEG] Server stopped\n");
}

// ============================================================
// 更新帧缓冲
// ============================================================
void MjpegServer::UpdateFrame(const cv::Mat& frame, int quality) {
    std::vector<uchar> buf;
    std::vector<int> params = {cv::IMWRITE_JPEG_QUALITY, quality};
    cv::imencode(".jpg", frame, buf, params);

    std::lock_guard<std::mutex> lock(frame_mutex_);
    jpeg_buffer_.swap(buf);
}

// ============================================================
// 主循环: accept 新客户端
// ============================================================
void MjpegServer::ServerLoop() {
    while (running_.load()) {
        struct sockaddr_in client_addr;
        socklen_t addr_len = sizeof(client_addr);

        // 设置 accept 超时 1s, 便于检查 running_ 状态
        fd_set readfds;
        FD_ZERO(&readfds);
        FD_SET(server_fd_, &readfds);

        struct timeval tv;
        tv.tv_sec  = 1;
        tv.tv_usec = 0;

        int ret = select(server_fd_ + 1, &readfds, nullptr, nullptr, &tv);
        if (ret <= 0) continue;

        int client_fd = accept(server_fd_, (struct sockaddr*)&client_addr, &addr_len);
        if (client_fd < 0) {
            if (errno == EINVAL || errno == EBADF) break;  // server closed
            continue;
        }

        // 禁用 Nagle 算法, 减少延迟
        int flag = 1;
        setsockopt(client_fd, IPPROTO_TCP, TCP_NODELAY, &flag, sizeof(flag));

        char ip_str[INET_ADDRSTRLEN];
        inet_ntop(AF_INET, &client_addr.sin_addr, ip_str, sizeof(ip_str));
        printf("[MJPEG] Client connected: %s:%d\n", ip_str, ntohs(client_addr.sin_port));

        // 每个客户端一个线程
        std::thread client_th(&MjpegServer::ClientHandler, this, client_fd);
        client_th.detach();
    }
}

// ============================================================
// 处理单个客户端
// ============================================================
void MjpegServer::ClientHandler(int client_fd) {
    // 读取 HTTP 请求 (不解析, 直接回复 MJPEG)
    char buf[4096];
    ssize_t n = recv(client_fd, buf, sizeof(buf) - 1, 0);
    if (n > 0) {
        buf[n] = '\0';
        // 打印请求第一行
        char* nl = strchr(buf, '\r');
        if (nl) *nl = '\0';
        printf("[MJPEG] Request: %s\n", buf);
    }

    SendMjpegHeader(client_fd);

    // 持续发送帧
    while (running_.load()) {
        bool sent = false;
        {
            std::lock_guard<std::mutex> lock(frame_mutex_);
            if (!jpeg_buffer_.empty()) {
                SendFrame(client_fd);
                sent = true;
            }
        }

        if (!sent) {
            // 暂无帧, 等 30ms
            usleep(30000);
            continue;
        }

        // 控制帧率 ~30fps
        usleep(33000);
    }

    close(client_fd);
}

// ============================================================
// HTTP 响应头
// ============================================================
void MjpegServer::SendMjpegHeader(int client_fd) {
    const char* header =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: multipart/x-mixed-replace; boundary=--mjpegboundary\r\n"
        "Cache-Control: no-cache, no-store, must-revalidate\r\n"
        "Pragma: no-cache\r\n"
        "Expires: 0\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Connection: close\r\n"
        "Max-Age: 0\r\n"
        "\r\n";
    send(client_fd, header, strlen(header), MSG_NOSIGNAL);
}

// ============================================================
// 发送一帧 (MJPEG multipart)
// ============================================================
void MjpegServer::SendFrame(int client_fd) {
    char part_header[256];
    int hdr_len = snprintf(part_header, sizeof(part_header),
        "--mjpegboundary\r\n"
        "Content-Type: image/jpeg\r\n"
        "Content-Length: %zu\r\n"
        "\r\n",
        jpeg_buffer_.size());

    // 发送边界头 + JPEG 数据
    if (send(client_fd, part_header, hdr_len, MSG_NOSIGNAL) < 0) return;
    send(client_fd, jpeg_buffer_.data(), jpeg_buffer_.size(), MSG_NOSIGNAL);

    // 结尾换行
    const char* end = "\r\n";
    send(client_fd, end, 2, MSG_NOSIGNAL);
}
