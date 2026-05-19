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
static constexpr float kConfThreshold = 0.5f;
static constexpr float kIouThreshold = 0.45f;
static constexpr float kMinBoxSize = 5.0f;

struct Detection {
  float x1;
  float y1;
  float x2;
  float y2;
  float score;
};

static inline float sigmoidf(float x) {
  return 1.0f / (1.0f + std::exp(-x));
}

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

static std::vector<Detection> nms(const std::vector<Detection>& dets, float iou_thr) {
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
      if (iou(sorted[i], sorted[j]) > iou_thr) suppressed[j] = true;
    }
  }
  return keep;
}

static std::vector<Detection> decode_yolox_head(const OutputInfo& oi) {
  std::vector<Detection> out;
  if (oi.shape.size() != 4 || oi.shape[1] < 6) {
    return out;
  }

  int channels = static_cast<int>(oi.shape[1]);
  int h = static_cast<int>(oi.shape[2]);
  int w = static_cast<int>(oi.shape[3]);

  std::cout << "Decoding output with shape: " << channels << "x" << h << "x" << w << std::endl;

  if (channels < 6 || h <= 0 || w <= 0) return out;

  const int hw = h * w;
  const int num_classes = channels - 5;
  const float stride = 640.0f / static_cast<float>(w);

  for (int gy = 0; gy < h; ++gy) {
    for (int gx = 0; gx < w; ++gx) {
      int base = gy * w + gx;
      float tx = read_as_float(oi, 0 * hw + base);
      float ty = read_as_float(oi, 1 * hw + base);
      float tw = read_as_float(oi, 2 * hw + base);
      float th = read_as_float(oi, 3 * hw + base);
      float obj_conf = read_as_float(oi, 4 * hw + base);
      if (obj_conf < kConfThreshold) continue;

      float max_class_conf = 0.0f;
      for (int class_idx = 0; class_idx < num_classes; ++class_idx) {
        float class_conf = read_as_float(oi, (5 + class_idx) * hw + base);
        if (class_conf > max_class_conf) {
          max_class_conf = class_conf;
        }
      }

      float score = obj_conf * max_class_conf;
      if (score < kConfThreshold) continue;

      float cx = (tx + static_cast<float>(gx)) * stride;
      float cy = (ty + static_cast<float>(gy)) * stride;
      float bw = std::exp(std::max(-10.0f, std::min(10.0f, tw))) * stride;
      float bh = std::exp(std::max(-10.0f, std::min(10.0f, th))) * stride;
      if (bw < kMinBoxSize || bh < kMinBoxSize) continue;

      Detection d;
      d.x1 = cx - bw * 0.5f;
      d.y1 = cy - bh * 0.5f;
      d.x2 = cx + bw * 0.5f;
      d.y2 = cy + bh * 0.5f;
      d.score = score;
      out.push_back(d);
    }
  }
  return out;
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

// Preprocess: load image, BGR->RGB, letterbox to 640x640, quantize uint8->int8.
// Quantization: int8 = uint8 + zero_point  (scale=1/255, zero=-128)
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

  // Layout: CHW int8
  int8_t* dst = reinterpret_cast<int8_t*>(input);
  for (int c = 0; c < channels; ++c) {
    for (int h = 0; h < height; ++h) {
      for (int w = 0; w < width; ++w) {
        uint8_t pixel = rgb.at<cv::Vec3b>(h, w)[c];
        float q = static_cast<float>(pixel) / qp.scale_factor +
                  static_cast<float>(qp.zero_point);
        int q_int = static_cast<int>(std::round(q));
        q_int = std::max(-128, std::min(127, q_int));
        dst[c * height * width + h * width + w] = static_cast<int8_t>(q_int);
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

// Draw detections for single-class "hand".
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

    std::cout << "det[" << i << "] class=hand conf=" << conf
              << "% bbox=(" << xmin << "," << ymin
              << "," << xmax << "," << ymax << ")" << std::endl;
    ++printed_dets;

    cv::rectangle(image_to_draw, cv::Point(xmin, ymin), cv::Point(xmax, ymax),
                  cv::Scalar(0, 255, 0), 2);
    cv::putText(image_to_draw, std::to_string(conf) + "%",
                cv::Point(xmin, std::max(0, ymin - 20)),
                cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(0, 255, 0), 1);
    cv::putText(image_to_draw, "class: hand",
                cv::Point(xmin, std::max(0, ymin - 8)),
                cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(0, 255, 0), 1);
  }
  std::cout << "Detected hands: " << printed_dets << std::endl;

  std::string folder = "/home/root/output_images/";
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
  else {
    std::cout << "Received " << output_info.size() << " outputs." << std::endl;
    std::cout << "Output shapes: ";
    for (size_t i = 0; i < output_info.size(); ++i) {
      std::cout << "Output[" << i << "]: [";
      for (size_t d = 0; d < output_info[i].shape.size(); ++d) {
        if (d > 0) std::cout << "x";
        std::cout << output_info[i].shape[d];
      }
      std::cout << "] ";
    }
    std::cout << std::endl;
    // print the qp for each output
    for (size_t i = 0; i < output_info.size(); ++i) {
      std::cout << "Output[" << i << "] quantization parameters: "
                << "scale=" << output_info[i].qp.scale_factor
                << ", zero_point=" << output_info[i].qp.zero_point << std::endl;
      std::cout << "Type: " << output_info[i].type << std::endl;
    }
    // print the model name
    std::cout << "Model name: " << model_name << std::endl;
  }

  int output_idx = output_info[0].global_idx;
  std::vector<Detection> all_dets;
  for (size_t i = 0; i < output_info.size(); ++i) {
    OutputInfo& oi = output_info[i];

    if (oi.shape.empty()) {
      std::cerr << "Output[" << i << "] has empty shape, skip." << std::endl;
      continue;
    }

    std::vector<Detection> decoded = decode_yolox_head(oi);
    std::cout << "Output[" << i << "] decoded detections: " << decoded.size() << std::endl;
    all_dets.insert(all_dets.end(), decoded.begin(), decoded.end());
  }

  if (all_dets.empty()) {
    std::cout << "Detected hands: 0" << std::endl;
    return;
  }

  std::vector<Detection> final_dets = nms(all_dets, kIouThreshold);
  draw_and_save_bboxes(final_dets, output_idx);
}
