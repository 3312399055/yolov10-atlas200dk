#ifndef YOLOV10_DETECTOR_H
#define YOLOV10_DETECTOR_H

#include <vector>
#include <string>
#include <memory>
#include <opencv2/opencv.hpp>

struct Detection {
    cv::Rect bbox;
    float confidence;
    int class_id;
    std::string class_name;
};

// 预处理结果 (从 Preprocess 返回, 传给 Infer)
struct PreMeta {
    std::shared_ptr<float> buffer;
    size_t size;
    float ratio;
    int pad_left, pad_top;
    int orig_w, orig_h;
};

// 推理原始输出
struct InferOutput {
    std::shared_ptr<float> data;
    int num_floats;    // = num_detections * 6
};

class Yolov10Detector {
public:
    Yolov10Detector(const std::string& model_path,
                    int input_w = 640,
                    int input_h = 640,
                    float conf_thresh = 0.25f,
                    const std::vector<std::string>& class_names = {"helicopter"});

    ~Yolov10Detector();

    bool Init();
    void Release();

    int InputWidth()  const { return input_w_; }
    int InputHeight() const { return input_h_; }
    float ConfThresh() const { return conf_thresh_; }
    const std::vector<std::string>& ClassNames() const { return class_names_; }

    // ---- 拆分为三步 (供流水线调用) ----
    PreMeta     Preprocess(const cv::Mat& frame);
    InferOutput Infer(const PreMeta& meta);
    std::vector<Detection> Postprocess(const InferOutput& out, const PreMeta& meta);
    void        DrawBoxes(cv::Mat& frame, const std::vector<Detection>& dets);

    // ---- 便捷方法: 三步合一 ----
    std::vector<Detection> Detect(cv::Mat& frame, bool draw = true);

private:
    std::string model_path_;
    int input_w_, input_h_;
    float conf_thresh_;
    std::vector<std::string> class_names_;
    std::vector<cv::Scalar> colors_;
    bool initialized_;

    void* resource_;   // AclLiteResource*
    void* model_;      // AclLiteModel*
};

#endif
