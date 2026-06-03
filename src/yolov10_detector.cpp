#include "yolov10_detector.h"
#include "AclLiteModel.h"
#include "AclLiteResource.h"
#include "AclLiteError.h"

#include <cmath>
#include <cstdio>
#include <fstream>

static const cv::Scalar kPalette[] = {
    {0, 0, 255}, {0, 255, 0}, {255, 0, 0},
    {0, 255, 255}, {255, 0, 255}, {255, 255, 0},
    {128, 0, 255}, {0, 128, 255},
};

Yolov10Detector::Yolov10Detector(const std::string& model_path,
                                 int input_w, int input_h,
                                 float conf_thresh,
                                 const std::vector<std::string>& class_names)
    : model_path_(model_path)
    , input_w_(input_w), input_h_(input_h)
    , conf_thresh_(conf_thresh)
    , class_names_(class_names)
    , resource_(nullptr), model_(nullptr)
    , initialized_(false)
{
    for (size_t i = 0; i < class_names_.size(); ++i)
        colors_.push_back(kPalette[i % 8]);
}

Yolov10Detector::~Yolov10Detector() { Release(); }

// ============================================================
// 初始化
// ============================================================
static bool ReadFileToMem(const char* path,
                          std::shared_ptr<char>& data, size_t& size) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file.is_open()) return false;
    size = file.tellg();
    file.seekg(0, std::ios::beg);
    char* buf = new char[size];
    file.read(buf, size);
    file.close();
    data = std::shared_ptr<char>(buf, std::default_delete<char[]>());
    return true;
}

bool Yolov10Detector::Init() {
    if (initialized_) return true;

    auto* res = new AclLiteResource();
    if (res->Init() != ACLLITE_OK) {
        fprintf(stderr, "[ERROR] AclLiteResource init failed\n");
        delete res;
        return false;
    }
    resource_ = res;

    std::shared_ptr<char> model_data;
    size_t model_size = 0;
    if (!ReadFileToMem(model_path_.c_str(), model_data, model_size)) {
        res->Release(); delete res; resource_ = nullptr;
        return false;
    }

    auto* m = new AclLiteModel();
    if (m->Init(model_data.get(), model_size) != ACLLITE_OK) {
        fprintf(stderr, "[ERROR] AclLiteModel init failed\n");
        delete m;
        res->Release(); delete res; resource_ = nullptr;
        return false;
    }
    model_ = m;

    printf("[INFO] Model loaded: %s (%dx%d, %zu classes)\n",
           model_path_.c_str(), input_w_, input_h_, class_names_.size());
    initialized_ = true;
    return true;
}

// ============================================================
// Step 1: 预处理 (线程安全, 不碰 model_)
// ============================================================
PreMeta Yolov10Detector::Preprocess(const cv::Mat& frame) {
    PreMeta meta;
    meta.orig_w = frame.cols;
    meta.orig_h = frame.rows;

    float ratio = std::min((float)input_w_ / frame.cols,
                           (float)input_h_ / frame.rows);
    int new_w = (int)(frame.cols * ratio);
    int new_h = (int)(frame.rows * ratio);

    cv::Mat resized;
    cv::resize(frame, resized, cv::Size(new_w, new_h), 0, 0, cv::INTER_LINEAR);

    cv::Mat canvas(input_h_, input_w_, CV_8UC3, cv::Scalar(114, 114, 114));
    int pad_l = (input_w_ - new_w) / 2;
    int pad_t = (input_h_ - new_h) / 2;
    resized.copyTo(canvas(cv::Rect(pad_l, pad_t, new_w, new_h)));

    meta.ratio    = ratio;
    meta.pad_left = pad_l;
    meta.pad_top  = pad_t;

    cv::cvtColor(canvas, canvas, cv::COLOR_BGR2RGB);
    canvas.convertTo(canvas, CV_32FC3, 1.0 / 255.0);

    cv::Mat blob = cv::dnn::blobFromImage(canvas, 1.0, cv::Size(),
                                          cv::Scalar(), false, false);

    size_t total = blob.total();
    auto buffer = std::shared_ptr<float>(
        new float[total], std::default_delete<float[]>());
    std::memcpy(buffer.get(), blob.ptr<float>(), total * sizeof(float));
    meta.buffer = buffer;
    meta.size   = total * sizeof(float);
    return meta;
}

// ============================================================
// Step 2: NPU 推理 (必须在单线程调用)
// ============================================================
InferOutput Yolov10Detector::Infer(const PreMeta& meta) {
    InferOutput out;
    out.data = nullptr;
    out.num_floats = 0;

    auto* m = static_cast<AclLiteModel*>(model_);

    // CreateInput → Execute → DestroyInput (必须三步, 否则连续调用会失败)
    AclLiteError ret = m->CreateInput(meta.buffer.get(), (uint32_t)meta.size);
    if (ret != ACLLITE_OK) {
        fprintf(stderr, "[ERROR] CreateInput failed: %d\n", ret);
        return out;
    }

    std::vector<InferenceOutput> outputs;
    ret = m->Execute(outputs);
    m->DestroyInput();

    if (ret != ACLLITE_OK || outputs.empty()) {
        fprintf(stderr, "[ERROR] Execute failed: %d\n", ret);
        return out;
    }

    int num_floats = outputs[0].size / sizeof(float);
    auto data = std::shared_ptr<float>(
        new float[num_floats], std::default_delete<float[]>());
    std::memcpy(data.get(), outputs[0].data.get(), outputs[0].size);

    out.data = data;
    out.num_floats = num_floats;
    return out;
}

// ============================================================
// Step 3: 后处理 (线程安全, 不碰 model_)
// ============================================================
std::vector<Detection> Yolov10Detector::Postprocess(
    const InferOutput& out, const PreMeta& meta) {
    std::vector<Detection> results;
    if (!out.data) return results;

    const float* data = out.data.get();
    int num_dets = out.num_floats / 6;

    for (int i = 0; i < num_dets; ++i) {
        float x1   = data[i * 6 + 0];
        float y1   = data[i * 6 + 1];
        float x2   = data[i * 6 + 2];
        float y2   = data[i * 6 + 3];
        float conf = data[i * 6 + 4];
        int   cls  = (int)data[i * 6 + 5];

        if (conf < conf_thresh_) continue;

        float fx1 = (x1 - meta.pad_left) / meta.ratio;
        float fy1 = (y1 - meta.pad_top)  / meta.ratio;
        float fx2 = (x2 - meta.pad_left) / meta.ratio;
        float fy2 = (y2 - meta.pad_top)  / meta.ratio;

        fx1 = std::max(0.0f, std::min(fx1, (float)meta.orig_w));
        fy1 = std::max(0.0f, std::min(fy1, (float)meta.orig_h));
        fx2 = std::max(0.0f, std::min(fx2, (float)meta.orig_w));
        fy2 = std::max(0.0f, std::min(fy2, (float)meta.orig_h));

        Detection det;
        det.bbox       = cv::Rect((int)fx1, (int)fy1,
                                  (int)(fx2 - fx1), (int)(fy2 - fy1));
        det.confidence = conf;
        det.class_id   = cls;
        det.class_name = (cls < (int)class_names_.size())
                             ? class_names_[cls]
                             : ("cls_" + std::to_string(cls));
        results.push_back(det);
    }
    return results;
}

// ============================================================
// Step 4: 画框 (线程安全)
// ============================================================
void Yolov10Detector::DrawBoxes(cv::Mat& frame,
                                const std::vector<Detection>& dets) {
    for (const auto& d : dets) {
        const auto& c = colors_[d.class_id % colors_.size()];
        cv::rectangle(frame, d.bbox, c, 2);

        std::string label = d.class_name + " " +
            std::to_string(d.confidence).substr(0, 4);

        int baseline;
        cv::Size ts = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX,
                                      0.5, 1, &baseline);
        cv::rectangle(frame,
            cv::Point(d.bbox.x, d.bbox.y - ts.height - 4),
            cv::Point(d.bbox.x + ts.width, d.bbox.y), c, cv::FILLED);
        cv::putText(frame, label,
            cv::Point(d.bbox.x, d.bbox.y - 4),
            cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 255, 255), 1);
    }
}

// ============================================================
// 便捷: 三步合一 (兼容旧接口)
// ============================================================
std::vector<Detection> Yolov10Detector::Detect(cv::Mat& frame, bool draw) {
    auto meta = Preprocess(frame);
    auto out  = Infer(meta);
    auto dets = Postprocess(out, meta);
    if (draw) DrawBoxes(frame, dets);
    return dets;
}

// ============================================================
// 释放
// ============================================================
void Yolov10Detector::Release() {
    if (model_) {
        auto* m = static_cast<AclLiteModel*>(model_);
        m->DestroyResource();
        delete m;
        model_ = nullptr;
    }
    if (resource_) {
        auto* r = static_cast<AclLiteResource*>(resource_);
        r->Release();
        delete r;
        resource_ = nullptr;
    }
    initialized_ = false;
    printf("[INFO] Resources released\n");
}
