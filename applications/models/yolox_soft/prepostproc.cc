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

// --- soft-object model constants -------------------------------------------------------------
// Class order is the alphabetical roboflow order from the dataset's
// _annotations.coco.json (category ids 1..5 -> model class ids 0..4).
static constexpr int   kNumClasses    = 5;
static const char*     kClassNames[]  = {"carrot", "coke", "egg", "pp_cup", "sponge"};
// BGR colours
static const cv::Scalar kClassColors[] = {
    cv::Scalar(0, 140, 255),  // carrot  - orange
    cv::Scalar(0, 0, 255),    // coke    - red
    cv::Scalar(0, 255, 255),  // egg     - yellow
    cv::Scalar(255, 0, 0),    // pp_cup  - blue
    cv::Scalar(0, 255, 0),    // sponge  - green
};
static constexpr float kConfThreshold = 0.4f;  // matches the ROS2 models_config.yaml entry
static constexpr float kIouThreshold  = 0.45f;
static constexpr float kMinBoxSize    = 5.0f;
static constexpr int   kInputSlots    = 4;

// --- shared state ----------------------------------------------------------------------------
static std::mutex g_image_mutex;

struct ImageContext {
  cv::Mat original_image;
  cv::Mat letterboxed_image;
  float scale = 1.0f;
  int   pad_x = 0;
  int   pad_y = 0;
};

static std::vector<ImageContext> g_image_contexts(8);
static std::atomic<int>          g_filecount{0};

// --- detection struct ------------------------------------------------------------------------
struct Detection {
  float x1, y1, x2, y2;
  float score;
  int   class_id;
};

// --- quantization helper ---------------------------------------------------------------------
static float read_as_float(const OutputInfo& oi, int idx) {
  switch (oi.type) {
    case IDP_TYPE_FLOAT:
      return reinterpret_cast<const float*>(oi.ptr)[idx];
    case IDP_TYPE_INT8: {
      int8_t v = reinterpret_cast<const int8_t*>(oi.ptr)[idx];
      return (static_cast<int>(v) - oi.qp.zero_point) * oi.qp.scale_factor;
    }
    case IDP_TYPE_UINT8: {
      uint8_t v = reinterpret_cast<const uint8_t*>(oi.ptr)[idx];
      return (static_cast<int>(v) - oi.qp.zero_point) * oi.qp.scale_factor;
    }
    case IDP_TYPE_INT16: {
      int16_t v = reinterpret_cast<const int16_t*>(oi.ptr)[idx];
      return (static_cast<int>(v) - oi.qp.zero_point) * oi.qp.scale_factor;
    }
    default:
      return 0.0f;
  }
}

// --- IoU / NMS -------------------------------------------------------------------------------
static float iou(const Detection& a, const Detection& b) {
  float xx1 = std::max(a.x1, b.x1);
  float yy1 = std::max(a.y1, b.y1);
  float xx2 = std::min(a.x2, b.x2);
  float yy2 = std::min(a.y2, b.y2);
  float inter = std::max(0.0f, xx2 - xx1) * std::max(0.0f, yy2 - yy1);
  float area_a = std::max(0.0f, a.x2 - a.x1) * std::max(0.0f, a.y2 - a.y1);
  float area_b = std::max(0.0f, b.x2 - b.x1) * std::max(0.0f, b.y2 - b.y1);
  return inter / (area_a + area_b - inter + 1e-6f);
}

// Class-agnostic greedy NMS (scores already sorted descending on entry).
static std::vector<Detection> nms(const std::vector<Detection>& dets, float iou_thr) {
  std::vector<Detection> sorted = dets;
  std::sort(sorted.begin(), sorted.end(),
            [](const Detection& a, const Detection& b) { return a.score > b.score; });

  std::vector<bool>      suppressed(sorted.size(), false);
  std::vector<Detection> keep;
  for (size_t i = 0; i < sorted.size(); ++i) {
    if (suppressed[i]) continue;
    keep.push_back(sorted[i]);
    for (size_t j = i + 1; j < sorted.size(); ++j) {
      if (!suppressed[j] && iou(sorted[i], sorted[j]) > iou_thr)
        suppressed[j] = true;
    }
  }
  return keep;
}

// --- YOLOX head decoder ----------------------------------------------------------------------
// Input layout: [1, C, H, W] where C = 4 + 1 + num_classes = 10 for this model.
// obj and cls values are already sigmoid-activated inside the ONNX graph
// (cut at the Concat nodes, after the sigmoid ops).
// Decoding:
//   cx = (tx + gx) * stride
//   cy = (ty + gy) * stride
//   bw = exp(clip(tw, -10, 10)) * stride
//   bh = exp(clip(th, -10, 10)) * stride
//   score = obj * max_cls_conf
static std::vector<Detection> decode_yolox_head(const OutputInfo& oi) {
  std::vector<Detection> out;
  if (oi.shape.size() != 4) return out;

  const int channels = static_cast<int>(oi.shape[1]);
  const int H        = static_cast<int>(oi.shape[2]);
  const int W        = static_cast<int>(oi.shape[3]);

  if (channels < 6 || H <= 0 || W <= 0) return out;

  const int   hw         = H * W;
  const int   num_classes = channels - 5;
  const float stride     = 640.0f / static_cast<float>(W);

  std::cout << "  decode_yolox_head: shape=[" << channels << "x" << H << "x" << W
            << "]  stride=" << stride << std::endl;

  for (int gy = 0; gy < H; ++gy) {
    for (int gx = 0; gx < W; ++gx) {
      const int base = gy * W + gx;

      const float obj_conf = read_as_float(oi, 4 * hw + base);
      if (obj_conf < kConfThreshold) continue;

      // find winning class
      float max_cls = 0.0f;
      int   best_cls = 0;
      for (int ci = 0; ci < num_classes; ++ci) {
        float c = read_as_float(oi, (5 + ci) * hw + base);
        if (c > max_cls) { max_cls = c; best_cls = ci; }
      }

      const float score = obj_conf * max_cls;
      if (score < kConfThreshold) continue;

      const float tx = read_as_float(oi, 0 * hw + base);
      const float ty = read_as_float(oi, 1 * hw + base);
      const float tw = read_as_float(oi, 2 * hw + base);
      const float th = read_as_float(oi, 3 * hw + base);

      const float cx = (tx + static_cast<float>(gx)) * stride;
      const float cy = (ty + static_cast<float>(gy)) * stride;
      const float bw = std::exp(std::max(-10.0f, std::min(10.0f, tw))) * stride;
      const float bh = std::exp(std::max(-10.0f, std::min(10.0f, th))) * stride;

      if (bw < kMinBoxSize || bh < kMinBoxSize) continue;

      Detection d;
      d.x1       = cx - bw * 0.5f;
      d.y1       = cy - bh * 0.5f;
      d.x2       = cx + bw * 0.5f;
      d.y2       = cy + bh * 0.5f;
      d.score    = score;
      d.class_id = best_cls;
      out.push_back(d);
    }
  }
  return out;
}

// --- letterbox (top-left placement, pad_x = pad_y = 0) ---------------------------------------
// Matches YOLOX's preproc() in data_augment.py used during training.
struct LetterboxResult {
  cv::Mat image;
  float   scale = 1.0f;
  int     pad_x = 0;
  int     pad_y = 0;
};

static LetterboxResult letterbox(const cv::Mat& src, int target_w, int target_h) {
  LetterboxResult result;
  result.scale = std::min(static_cast<float>(target_w) / src.cols,
                          static_cast<float>(target_h) / src.rows);
  const int new_w = static_cast<int>(src.cols * result.scale);
  const int new_h = static_cast<int>(src.rows * result.scale);
  // Top-left placement: pad_x = pad_y = 0
  result.pad_x = 0;
  result.pad_y = 0;

  cv::Mat resized;
  cv::resize(src, resized, cv::Size(new_w, new_h), 0, 0, cv::INTER_LINEAR);

  result.image = cv::Mat(target_h, target_w, CV_8UC3, cv::Scalar(114, 114, 114));
  resized.copyTo(result.image(cv::Rect(0, 0, new_w, new_h)));
  return result;
}

// --- preprocess ------------------------------------------------------------------------------
// Load image, BGR->RGB, letterbox to 640x640, quantize float->int8.
// Quantization: int8 = round(uint8 / scale_factor) + zero_point,
// clipped to [-128, 127].
void preprocess_input(const char* model_name, const int input_idx, void* input,
                      tvm::runtime::ShapeTuple shape, IndependentType dtype,
                      const char* path_to_input_file,
                      const quantization_parameters& qp) {
  std::cout << "[yolox_soft] Loading image: " << path_to_input_file << std::endl;

  const int channels = static_cast<int>(shape[1]);
  const int height   = static_cast<int>(shape[2]);
  const int width    = static_cast<int>(shape[3]);

  std::cout << "[yolox_soft] Input shape: " << channels << "x" << height << "x" << width
            << "  dtype=" << dtype << std::endl;

  cv::Mat bgr = cv::imread(path_to_input_file);
  if (bgr.empty()) {
    std::cerr << "[yolox_soft] Error: could not read image " << path_to_input_file << std::endl;
    return;
  }

  LetterboxResult lb = letterbox(bgr, width, height);

  {
    std::lock_guard<std::mutex> lock(g_image_mutex);
    if (input_idx >= 0) {
      int slot = input_idx % kInputSlots;
      if (slot < static_cast<int>(g_image_contexts.size())) {
        g_image_contexts[slot].original_image    = bgr.clone();
        g_image_contexts[slot].letterboxed_image = lb.image.clone();
        g_image_contexts[slot].scale             = lb.scale;
        g_image_contexts[slot].pad_x             = lb.pad_x;
        g_image_contexts[slot].pad_y             = lb.pad_y;
      }
    }
  }

  cv::Mat rgb;
  cv::cvtColor(lb.image, rgb, cv::COLOR_BGR2RGB);

  int8_t* dst = reinterpret_cast<int8_t*>(input);
  for (int c = 0; c < channels; ++c) {
    for (int h = 0; h < height; ++h) {
      for (int w = 0; w < width; ++w) {
        uint8_t pixel = rgb.at<cv::Vec3b>(h, w)[c];
        float   q     = static_cast<float>(pixel) / qp.scale_factor
                        + static_cast<float>(qp.zero_point);
        int q_int = static_cast<int>(std::round(q));
        q_int = std::max(-128, std::min(127, q_int));
        dst[c * height * width + h * width + w] = static_cast<int8_t>(q_int);
      }
    }
  }
}

// --- coordinate remapping --------------------------------------------------------------------
static float map_x_to_original(float x, const ImageContext& ctx) {
  if (ctx.original_image.empty()) return x;
  float mapped = (x - static_cast<float>(ctx.pad_x)) / ctx.scale;
  return std::max(0.0f, std::min(mapped, static_cast<float>(ctx.original_image.cols - 1)));
}

static float map_y_to_original(float y, const ImageContext& ctx) {
  if (ctx.original_image.empty()) return y;
  float mapped = (y - static_cast<float>(ctx.pad_y)) / ctx.scale;
  return std::max(0.0f, std::min(mapped, static_cast<float>(ctx.original_image.rows - 1)));
}

// --- draw & save -----------------------------------------------------------------------------
static void draw_and_save_bboxes(const std::vector<Detection>& dets, int output_idx) {
  cv::Mat       image_to_draw;
  ImageContext  ctx;
  {
    std::lock_guard<std::mutex> lock(g_image_mutex);
    if (output_idx >= 0) {
      int slot = output_idx % kInputSlots;
      if (slot < static_cast<int>(g_image_contexts.size())) {
        ctx           = g_image_contexts[slot];
        image_to_draw = ctx.original_image.empty()
                          ? ctx.letterboxed_image.clone()
                          : ctx.original_image.clone();
      }
    }
  }

  if (image_to_draw.empty()) return;

  const int max_boxes    = std::min(static_cast<int>(dets.size()), 40);
  int       printed_dets = 0;

  for (int i = 0; i < max_boxes; ++i) {
    int xmin = static_cast<int>(std::round(map_x_to_original(dets[i].x1, ctx)));
    int ymin = static_cast<int>(std::round(map_y_to_original(dets[i].y1, ctx)));
    int xmax = static_cast<int>(std::round(map_x_to_original(dets[i].x2, ctx)));
    int ymax = static_cast<int>(std::round(map_y_to_original(dets[i].y2, ctx)));
    xmin = std::max(0, xmin);
    ymin = std::max(0, ymin);
    xmax = std::min(image_to_draw.cols - 1, xmax);
    ymax = std::min(image_to_draw.rows - 1, ymax);
    if (xmax <= xmin || ymax <= ymin) continue;

    const int        cid   = std::max(0, std::min(dets[i].class_id, kNumClasses - 1));
    const cv::Scalar color = kClassColors[cid];
    const float      conf  = dets[i].score * 100.0f;
    std::string      label = std::string(kClassNames[cid]) + " " +
                             std::to_string(static_cast<int>(conf)) + "%";

    std::cout << "det[" << i << "] class=" << kClassNames[cid]
              << " conf=" << conf
              << "% bbox=(" << xmin << "," << ymin << "," << xmax << "," << ymax << ")"
              << std::endl;
    ++printed_dets;

    cv::rectangle(image_to_draw, cv::Point(xmin, ymin), cv::Point(xmax, ymax), color, 2);
    // label background
    int      baseline = 0;
    cv::Size ts = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, 0.5, 1, &baseline);
    cv::rectangle(image_to_draw,
                  cv::Point(xmin, std::max(0, ymin - ts.height - baseline - 2)),
                  cv::Point(xmin + ts.width, ymin),
                  color, cv::FILLED);
    cv::putText(image_to_draw, label,
                cv::Point(xmin, std::max(0, ymin - baseline)),
                cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
  }
  std::cout << "[yolox_soft] Detected objects: " << printed_dets << std::endl;

  std::string folder = "/home/ubuntu/output_images/";
  if (!std::filesystem::exists(folder))
    std::filesystem::create_directory(folder);

  int filecount = ++g_filecount;
  std::stringstream filename;
  filename << folder << "soft_" << std::setw(4) << std::setfill('0') << filecount << ".jpg";

  if (!cv::imwrite(filename.str(), image_to_draw))
    std::cerr << "[yolox_soft] Error: could not save " << filename.str() << std::endl;
  else
    std::cout << "[yolox_soft] Saved: " << filename.str() << std::endl;
}

// --- postprocess -----------------------------------------------------------------------------
void postprocess_output(const char* model_name, std::vector<OutputInfo>& output_info) {
  if (output_info.empty()) {
    std::cerr << "[yolox_soft] No outputs received." << std::endl;
    return;
  }

  std::cout << "[yolox_soft] postprocess: " << output_info.size() << " output(s): ";
  for (size_t i = 0; i < output_info.size(); ++i) {
    std::cout << "[";
    for (size_t d = 0; d < output_info[i].shape.size(); ++d) {
      if (d > 0) std::cout << "x";
      std::cout << output_info[i].shape[d];
    }
    std::cout << "] ";
  }
  std::cout << std::endl;

  const int          output_idx = output_info[0].global_idx;
  std::vector<Detection> all_dets;

  for (size_t i = 0; i < output_info.size(); ++i) {
    const OutputInfo& oi = output_info[i];
    if (oi.shape.empty()) {
      std::cerr << "[yolox_soft] Output[" << i << "] has empty shape, skip." << std::endl;
      continue;
    }
    std::vector<Detection> decoded = decode_yolox_head(oi);
    all_dets.insert(all_dets.end(), decoded.begin(), decoded.end());
  }

  std::vector<Detection> final_dets = nms(all_dets, kIouThreshold);
  std::cout << "[yolox_soft] detections after NMS: " << final_dets.size() << std::endl;

  draw_and_save_bboxes(final_dets, output_idx);
}
