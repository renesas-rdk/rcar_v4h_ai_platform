#include "prepostproc.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

static std::mutex g_image_mutex;
struct ImageContext {
  cv::Mat original_image;
  cv::Mat letterboxed_image;
  float scale = 1.0f;
  int pad_x = 0;
  int pad_y = 0;
};

static std::vector<ImageContext> g_image_contexts(8);
static std::atomic<int> g_filecount{0};
static constexpr int kInputSlots = 4;
static constexpr float kConfThreshold = 0.3f;
static constexpr float kIouThreshold = 0.45f;
static constexpr float kMinBoxSize = 5.0f;

// Adjust these to your model
static constexpr int kImageSize   = 640;    // model input size (yolov8m_chess_640.onnx: 640x640)
static constexpr int kNumClasses  = 12;     // chess pieces: 12 classes (output0 [1,16,8400] = 4 bbox + 12)

// // If your model outputs raw logits and thresholding happens before sigmoid,
// // enable mode as needed. Since exact enum is not provided in context, keep simple flags.
// static constexpr bool kPredictionNeedsSigmoid = true;
// static constexpr bool kThresholdOnLogit       = false;

struct Detection {
  float x1;
  float y1;
  float x2;
  float y2;
  float score;
  int class_id;
};

static float read_as_float(const OutputInfo& oi, int idx) {
  switch (oi.type) {
    case IDP_TYPE_FLOAT:
      return reinterpret_cast<float*>(oi.ptr)[idx];
    case IDP_TYPE_INT8: {
      int8_t v = reinterpret_cast<int8_t*>(oi.ptr)[idx];
      return (static_cast<int>(v) - oi.qp.zero_point) * oi.qp.scale_factor;
    }
    case IDP_TYPE_UINT8: {
      uint8_t v = reinterpret_cast<uint8_t*>(oi.ptr)[idx];
      return (static_cast<int>(v) - oi.qp.zero_point) * oi.qp.scale_factor;
    }
    case IDP_TYPE_INT16: {
      int16_t v = reinterpret_cast<int16_t*>(oi.ptr)[idx];
      return (static_cast<int>(v) - oi.qp.zero_point) * oi.qp.scale_factor;
    }
    default:
      return 0.0f;
  }
}

static float iou(const Detection& a, const Detection& b) {
  float xx1 = std::max(a.x1, b.x1);
  float yy1 = std::max(a.y1, b.y1);
  float xx2 = std::min(a.x2, b.x2);
  float yy2 = std::min(a.y2, b.y2);
  float w = std::max(0.0f, xx2 - xx1);
  float h = std::max(0.0f, yy2 - yy1);
  float inter = w * h;
  float area_a = std::max(0.0f, a.x2 - a.x1) * std::max(0.0f, a.y2 - a.y1);
  float area_b = std::max(0.0f, b.x2 - b.x1) * std::max(0.0f, b.y2 - b.y1);
  float uni = area_a + area_b - inter + 1e-6f;
  return inter / uni;
}

// class-aware NMS to match yolov8_detect_model.cpp better [3]
static std::vector<Detection> nms_batched(const std::vector<Detection>& dets, float iou_thr) {
  std::vector<Detection> sorted = dets;
  std::sort(sorted.begin(), sorted.end(),
            [](const Detection& a, const Detection& b) { return a.score > b.score; });

  std::vector<Detection> keep;
  std::vector<bool> suppressed(sorted.size(), false);
  for (size_t i = 0; i < sorted.size(); ++i) {
    if (suppressed[i]) continue;
    keep.push_back(sorted[i]);
    for (size_t j = i + 1; j < sorted.size(); ++j) {
      if (suppressed[j]) continue;
      if (sorted[i].class_id != sorted[j].class_id) continue;
      if (iou(sorted[i], sorted[j]) > iou_thr) suppressed[j] = true;
    }
  }
  return keep;
}

struct LetterboxResult {
  cv::Mat image;
  float scale = 1.0f;
  int pad_x = 0;
  int pad_y = 0;
};

// Letterbox resize: scale image to fit target_w x target_h while preserving
// aspect ratio, pad remaining area with (114, 114, 114).
static LetterboxResult letterbox(const cv::Mat& src, int target_w, int target_h) {
  LetterboxResult result;
  result.scale = std::min(static_cast<float>(target_w) / src.cols,
                          static_cast<float>(target_h) / src.rows);
  int new_w = static_cast<int>(src.cols * result.scale);
  int new_h = static_cast<int>(src.rows * result.scale);
  result.pad_x = (target_w - new_w) / 2;
  result.pad_y = (target_h - new_h) / 2;

  cv::Mat resized;
  cv::resize(src, resized, cv::Size(new_w, new_h), 0, 0, cv::INTER_LINEAR);

  result.image = cv::Mat(target_h, target_w, CV_8UC3, cv::Scalar(114, 114, 114));
  resized.copyTo(result.image(cv::Rect(result.pad_x, result.pad_y, new_w, new_h)));
  return result;
}

// Preprocess: load image, BGR->RGB, letterbox to kImageSize x kImageSize.
// If dtype==float32: writes normalized [0.0, 1.0] float values (CHW).
// If dtype==int8:    quantizes via qp from exec_config.json "quantize" block.
void preprocess_input(const char* model_name, const int input_idx, void* input,
                      tvm::runtime::ShapeTuple shape, IndependentType dtype,
                      const char* path_to_input_file,
                      const quantization_parameters& qp) {
  std::cout << "Loading image: " << path_to_input_file << std::endl;

  int channels = shape[1];
  int height   = shape[2];
  int width    = shape[3];

  std::cout << "Input shape: " << channels << "x" << height << "x" << width
            << ", dtype=" << dtype << std::endl;

  cv::Mat bgr = cv::imread(path_to_input_file);
  if (bgr.empty()) {
    std::cerr << "Error: could not read image " << path_to_input_file << std::endl;
    return;
  }

  LetterboxResult lb = letterbox(bgr, width, height);
  {
    std::lock_guard<std::mutex> lock(g_image_mutex);
    if (input_idx >= 0) {
      int slot = input_idx % kInputSlots;
      if (slot < static_cast<int>(g_image_contexts.size())) {
        g_image_contexts[slot].original_image = bgr.clone();
        g_image_contexts[slot].letterboxed_image = lb.image.clone();
        g_image_contexts[slot].scale = lb.scale;
        g_image_contexts[slot].pad_x = lb.pad_x;
        g_image_contexts[slot].pad_y = lb.pad_y;
      }
    }
  }

  cv::Mat rgb;
  cv::cvtColor(lb.image, rgb, cv::COLOR_BGR2RGB);

  if (dtype == IDP_TYPE_FLOAT) {
    // float32 model input: write normalized [0.0, 1.0] values, CHW layout
    float* dst = reinterpret_cast<float*>(input);
    for (int c = 0; c < channels; ++c) {
      for (int h = 0; h < height; ++h) {
        for (int w = 0; w < width; ++w) {
          uint8_t pixel = rgb.at<cv::Vec3b>(h, w)[c];
          dst[c * height * width + h * width + w] = static_cast<float>(pixel) / 255.0f;
        }
      }
    }
  } else {
    // int8 model input: quantize using scale/zero from exec_config.json "quantize" block
    int8_t* dst = reinterpret_cast<int8_t*>(input);
    for (int c = 0; c < channels; ++c) {
      for (int h = 0; h < height; ++h) {
        for (int w = 0; w < width; ++w) {
          uint8_t pixel = rgb.at<cv::Vec3b>(h, w)[c];
          float normalized = static_cast<float>(pixel) / 255.0f;
          float q = normalized / qp.scale_factor + static_cast<float>(qp.zero_point);
          int q_int = static_cast<int>(std::round(q));
          q_int = std::max(-128, std::min(127, q_int));
          dst[c * height * width + h * width + w] = static_cast<int8_t>(q_int);
        }
      }
    }
  }
}

static float map_x_to_original(float x, const ImageContext& context) {
  if (context.original_image.empty()) return x;
  float mapped = (x - static_cast<float>(context.pad_x)) / context.scale;
  return std::max(0.0f, std::min(mapped, static_cast<float>(context.original_image.cols - 1)));
}

static float map_y_to_original(float y, const ImageContext& context) {
  if (context.original_image.empty()) return y;
  float mapped = (y - static_cast<float>(context.pad_y)) / context.scale;
  return std::max(0.0f, std::min(mapped, static_cast<float>(context.original_image.rows - 1)));
}

// Chess-pieces 12 class names.
// NOTE: order must match the training data.yaml. Default below is the standard
// alphabetical Roboflow chess-pieces ordering -- correct it here if your dataset differs.
static const char* kChessClassNames[kNumClasses] = {
  "black-bishop", "black-king", "black-knight", "black-pawn", "black-queen", "black-rook",
  "white-bishop", "white-king", "white-knight", "white-pawn", "white-queen", "white-rook"
};

static void draw_and_save_bboxes(const std::vector<Detection>& dets, int output_idx) {
  cv::Mat image_to_draw;
  ImageContext image_context;
  {
    std::lock_guard<std::mutex> lock(g_image_mutex);
    if (output_idx >= 0) {
      int slot = output_idx % kInputSlots;
      if (slot < static_cast<int>(g_image_contexts.size())) {
        image_context = g_image_contexts[slot];
        image_to_draw = image_context.original_image.empty()
                          ? image_context.letterboxed_image.clone()
                          : image_context.original_image.clone();
      }
    }
  }

  if (image_to_draw.empty()) {
    // Common app may still emit callbacks when no matching cached input image
    // is available for this output index. Skip quietly.
    return;
  }

  const int max_boxes = std::min(static_cast<int>(dets.size()), 40);
  int printed_dets = 0;
  for (int i = 0; i < max_boxes; ++i) {
    int xmin = static_cast<int>(std::round(map_x_to_original(dets[i].x1, image_context)));
    int ymin = static_cast<int>(std::round(map_y_to_original(dets[i].y1, image_context)));
    int xmax = static_cast<int>(std::round(map_x_to_original(dets[i].x2, image_context)));
    int ymax = static_cast<int>(std::round(map_y_to_original(dets[i].y2, image_context)));
    xmin = std::max(0, xmin);
    ymin = std::max(0, ymin);
    xmax = std::min(image_to_draw.cols - 1, xmax);
    ymax = std::min(image_to_draw.rows - 1, ymax);
    if (xmax <= xmin || ymax <= ymin) continue;

    float conf = dets[i].score * 100.0f;
    int cls_id = dets[i].class_id;
    const char* cls_name = (cls_id >= 0 && cls_id < kNumClasses) ? kChessClassNames[cls_id] : "unknown";

    std::cout << "det[" << i << "] class=" << cls_name
          << " class_id=" << cls_id
          << " conf=" << conf
          << "% bbox=(" << xmin << "," << ymin
          << "," << xmax << "," << ymax << ")" << std::endl;
    ++printed_dets;

    cv::rectangle(image_to_draw, cv::Point(xmin, ymin), cv::Point(xmax, ymax),
                  cv::Scalar(0, 255, 0), 2);
    std::string label = std::string(cls_name) + " " +
                        std::to_string(static_cast<int>(conf)) + "%";
    cv::putText(image_to_draw, label,
                cv::Point(xmin, std::max(0, ymin - 5)),
                cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(0, 255, 0), 1);
  }
  std::cout << "Detected objects: " << printed_dets << std::endl;

  std::string folder = "/home/ubuntu/output_images/";
  if (!std::filesystem::exists(folder)) {
    std::filesystem::create_directory(folder);
  }

  int filecount = ++g_filecount;
  std::stringstream filename;
  filename << folder << "filename_" << std::setw(4) << std::setfill('0')
           << filecount << ".jpg";

  if (!cv::imwrite(filename.str(), image_to_draw)) {
    std::cerr << "Error: could not save image " << filename.str() << std::endl;
  } else {
    std::cout << "Saved image with detections: " << filename.str() << std::endl;
  }
}

void postprocess_output(const char* model_name, std::vector<OutputInfo>& output_info) {
  if (output_info.empty()) {
    std::cerr << "No outputs received." << std::endl;
    return;
  }

  std::cout << "Received " << output_info.size() << " outputs." << std::endl;
  for (size_t i = 0; i < output_info.size(); ++i) {
    std::cout << "Output[" << i << "]: [";
    for (size_t d = 0; d < output_info[i].shape.size(); ++d) {
      if (d > 0) std::cout << "x";
      std::cout << output_info[i].shape[d];
    }
    std::cout << "] scale=" << output_info[i].qp.scale_factor
              << " zp=" << output_info[i].qp.zero_point
              << " type=" << output_info[i].type << std::endl;
  }
  std::cout << "Model name: " << model_name << std::endl;

  int output_idx = output_info[0].global_idx;

  // Full model (no cut postprocess): single output tensor [1, 16, 21504]
  // channels 0..3   : cx, cy, w, h in 1024x1024 letterboxed pixel space (already decoded)
  // channels 4..15  : per-class scores for 12 chess classes (already sigmoid-activated)
  const OutputInfo& out = output_info[0];
  if (out.shape.size() < 2) {
    std::cerr << "Unexpected output ndim: " << out.shape.size() << std::endl;
    return;
  }

  // Accept [1, 16, 21504] (3-D) or [16, 21504] (2-D) layouts
  int channels, grid_points;
  if (out.shape.size() >= 3) {
    channels    = static_cast<int>(out.shape[1]);
    grid_points = static_cast<int>(out.shape[2]);
  } else {
    channels    = static_cast<int>(out.shape[0]);
    grid_points = static_cast<int>(out.shape[1]);
  }

  // For chess model: expect exactly 16 channels (4 bbox + 12 classes)
  const int expected_channels = 4 + kNumClasses;
  if (channels != expected_channels || grid_points <= 0) {
    std::cerr << "Invalid output shape for chess model: channels=" << channels
              << " (expected " << expected_channels << ") grid_points=" << grid_points << std::endl;
    return;
  }
  const int num_classes = kNumClasses;
  std::cout << "Chess model decode: channels=" << channels
            << " grid_points=" << grid_points
            << " num_classes=" << num_classes << std::endl;

  // Decode detections directly from the single output tensor
  std::vector<Detection> all_dets;
  for (int i = 0; i < grid_points; ++i) {
    // Find best class score among channels 4..(4+num_classes-1)
    float max_score = 0.0f;
    int best_class  = -1;
    for (int c = 0; c < num_classes; ++c) {
      float score = read_as_float(out, (4 + c) * grid_points + i);
      if (score > max_score) {
        max_score  = score;
        best_class = c;
      }
    }

    if (best_class < 0 || max_score <= kConfThreshold) continue;

    float cx = read_as_float(out, 0 * grid_points + i);
    float cy = read_as_float(out, 1 * grid_points + i);
    float bw = read_as_float(out, 2 * grid_points + i);
    float bh = read_as_float(out, 3 * grid_points + i);

    if (bw < kMinBoxSize || bh < kMinBoxSize) continue;

    Detection d;
    d.x1      = cx - bw * 0.5f;
    d.y1      = cy - bh * 0.5f;
    d.x2      = cx + bw * 0.5f;
    d.y2      = cy + bh * 0.5f;
    d.score   = max_score;
    d.class_id = best_class;
    all_dets.push_back(d);
  }

  std::cout << "Decoded detections before NMS: " << all_dets.size() << std::endl;

  if (all_dets.empty()) {
    std::cout << "Detected objects: 0" << std::endl;
    return;
  }

  std::vector<Detection> final_dets = nms_batched(all_dets, kIouThreshold);
  draw_and_save_bboxes(final_dets, output_idx);
}
