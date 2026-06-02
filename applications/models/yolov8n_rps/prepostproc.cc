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

// Adjust these to your model
static constexpr int kNumScales   = 3;
static constexpr int kRegMax      = 16;     // typical YOLOv8 DFL
static constexpr int kImageSize   = 640;    // model input size
static constexpr int kNumClasses  = 3;

// If your model outputs raw logits and thresholding happens before sigmoid,
// enable mode as needed. Since exact enum is not provided in context, keep simple flags.
static constexpr bool kPredictionNeedsSigmoid = true;
static constexpr bool kThresholdOnLogit       = false;

struct Detection {
  float x1;
  float y1;
  float x2;
  float y2;
  float score;
  int class_id;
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


static void softmax_vec(const float* src, int len, float* dst) {
  float maxv = src[0];
  for (int i = 1; i < len; ++i) maxv = std::max(maxv, src[i]);

  float sum = 0.0f;
  for (int i = 0; i < len; ++i) {
    dst[i] = std::exp(src[i] - maxv);
    sum += dst[i];
  }

  if (sum <= 0.0f) return;
  for (int i = 0; i < len; ++i) dst[i] /= sum;
}

// expectation over [0..kRegMax-1]
static float stage_conv(const float* prob, int len) {
  float out = 0.0f;
  for (int i = 0; i < len; ++i) out += prob[i] * static_cast<float>(i);
  return out;
}

// These stage helpers are inferred from yolov8_detect_model.cpp flow [3].
// They create center/size from l,t,r,b style distances on the grid.
static void stage_sub_0(const std::vector<float>& in, int H, int W, std::vector<float>& out) {
  out.resize(H * W);
  for (int y = 0; y < H; ++y) {
    for (int x = 0; x < W; ++x) {
      const float param = static_cast<float>(x) + 0.5f;
      out[y * W + x] = param - in[y * W + x];
    }
  }
}

static void stage_sub_1(const std::vector<float>& in, int H, int W, std::vector<float>& out) {
  out.resize(H * W);
  for (int y = 0; y < H; ++y) {
    for (int x = 0; x < W; ++x) {
      const float param = static_cast<float>(y) + 0.5f;
      out[y * W + x] = param - in[y * W + x];
    }
  }
}

static void stage_add_0(const std::vector<float>& in, int H, int W, std::vector<float>& out) {
  out.resize(H * W);
  for (int y = 0; y < H; ++y) {
    for (int x = 0; x < W; ++x) {
      const float param = static_cast<float>(x) + 0.5f;
      out[y * W + x] = param + in[y * W + x];
    }
  }
}

static void stage_add_1(const std::vector<float>& in, int H, int W, std::vector<float>& out) {
  out.resize(H * W);
  for (int y = 0; y < H; ++y) {
    for (int x = 0; x < W; ++x) {
      const float param = static_cast<float>(y) + 0.5f;
      out[y * W + x] = param + in[y * W + x];
    }
  }
}

static void stage_mul(float* data, int H, int W, float scale, int div = 1) {
  const int HW = H * W;
  const float factor = scale / static_cast<float>(div);
  for (int i = 0; i < HW; ++i) {
    data[i] *= factor;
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

// static std::vector<Detection> nms(const std::vector<Detection>& dets, float iou_thr) {
//   std::vector<Detection> sorted = dets;
//   std::sort(sorted.begin(), sorted.end(),
//             [](const Detection& a, const Detection& b) { return a.score > b.score; });

//   std::vector<Detection> keep;
//   std::vector<bool> suppressed(sorted.size(), false);
//   for (size_t i = 0; i < sorted.size(); ++i) {
//     if (suppressed[i]) continue;
//     keep.push_back(sorted[i]);
//     for (size_t j = i + 1; j < sorted.size(); ++j) {
//       if (suppressed[j]) continue;
//       if (iou(sorted[i], sorted[j]) > iou_thr) suppressed[j] = true;
//     }
//   }
//   return keep;
// }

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

static void split_output_tensors(const std::vector<OutputInfo>& output_info,
                                 std::vector<const OutputInfo*>& prediction_tensors,
                                 std::vector<const OutputInfo*>& dfl_tensors) {
  // yolov8_detect_model.cpp:
  // even idx => prediction, odd idx => DFL [3]
  for (size_t i = 0; i < output_info.size(); ++i) {
    if (output_info[i].shape.empty()) continue;
    if ((i % 2) == 0) prediction_tensors.push_back(&output_info[i]);
    else dfl_tensors.push_back(&output_info[i]);
  }
}

static void sigmoid_process(const OutputInfo& oi, std::vector<float>& out, int num_classes) {
  if (oi.shape.size() != 4) return;

  const int C  = static_cast<int>(oi.shape[1]);
  const int H  = static_cast<int>(oi.shape[2]);
  const int W  = static_cast<int>(oi.shape[3]);
  const int HW = H * W;

  // prediction tensor is class channels only per yolov8 split flow [3]
  // output layout kept as CHW flattened: [C, HW]
  out.resize(static_cast<size_t>(C) * HW);

  for (int c = 0; c < C; ++c) {
    for (int i = 0; i < HW; ++i) {
      float v = read_as_float(oi, c * HW + i);
      out[c * HW + i] = kPredictionNeedsSigmoid ? sigmoidf(v) : v;
    }
  }
}

static void dfl_process(const OutputInfo& oi, std::vector<float>& dfl_all_out) {
  if (oi.shape.size() != 4) {
    dfl_all_out.clear();
    return;
  }

  const int C  = static_cast<int>(oi.shape[1]);  // usually 64 = 4 * REG_MAX
  const int H  = static_cast<int>(oi.shape[2]);
  const int W  = static_cast<int>(oi.shape[3]);
  const int HW = H * W;
  const int coords = C / kRegMax; // expected 4

  if (coords != 4 || H <= 0 || W <= 0) {
    dfl_all_out.clear();
    return;
  }

  // CHW -> HWC
  std::vector<float> dfl_hwc(static_cast<size_t>(C) * HW);
  for (int y = 0; y < H; ++y) {
    for (int x = 0; x < W; ++x) {
      int p = y * W + x;
      for (int c = 0; c < C; ++c) {
        dfl_hwc[static_cast<size_t>(p) * C + c] = read_as_float(oi, c * HW + p);
      }
    }
  }

  // softmax each REG_MAX group
  std::vector<float> softmaxed(static_cast<size_t>(C) * HW);
  std::vector<float> tmp(kRegMax);
  for (int p = 0; p < HW; ++p) {
    const float* src = dfl_hwc.data() + static_cast<size_t>(p) * C;
    float* dst = softmaxed.data() + static_cast<size_t>(p) * C;
    for (int g = 0; g < coords; ++g) {
      softmax_vec(src + g * kRegMax, kRegMax, dst + g * kRegMax);
    }
  }

  // stage_conv
  std::vector<float> staged(static_cast<size_t>(HW) * coords);
  for (int p = 0; p < HW; ++p) {
    const float* src = softmaxed.data() + static_cast<size_t>(p) * C;
    for (int g = 0; g < coords; ++g) {
      staged[static_cast<size_t>(p) * coords + g] =
          stage_conv(src + g * kRegMax, kRegMax);
    }
  }

  std::vector<float> intm_2_0(HW), intm_2_1(HW), intm_2_2(HW), intm_2_3(HW);
  for (int p = 0; p < HW; ++p) {
    intm_2_0[p] = staged[static_cast<size_t>(p) * 4 + 0];
    intm_2_1[p] = staged[static_cast<size_t>(p) * 4 + 1];
    intm_2_2[p] = staged[static_cast<size_t>(p) * 4 + 2];
    intm_2_3[p] = staged[static_cast<size_t>(p) * 4 + 3];
  }

  std::vector<float> intm_3_sub_0, intm_3_sub_1, intm_3_add_0, intm_3_add_1;
  stage_sub_0(intm_2_0, H, W, intm_3_sub_0);
  stage_sub_1(intm_2_1, H, W, intm_3_sub_1);
  stage_add_0(intm_2_2, H, W, intm_3_add_0);
  stage_add_1(intm_2_3, H, W, intm_3_add_1);

  std::vector<float> intm_4_add_out_0(HW);
  std::vector<float> intm_4_add_out_1(HW);
  std::vector<float> intm_4_sub_out_0(HW);
  std::vector<float> intm_4_sub_out_1(HW);

  for (int i = 0; i < HW; ++i) {
    const float sub0 = intm_3_sub_0[i];
    const float sub1 = intm_3_sub_1[i];
    const float add0 = intm_3_add_0[i];
    const float add1 = intm_3_add_1[i];

    intm_4_add_out_0[i] = sub0 + add0;
    intm_4_add_out_1[i] = sub1 + add1;
    intm_4_sub_out_0[i] = add0 - sub0;
    intm_4_sub_out_1[i] = add1 - sub1;
  }

  stage_mul(intm_4_add_out_0.data(), H, W, static_cast<float>(kImageSize) / H, 2);
  stage_mul(intm_4_add_out_1.data(), H, W, static_cast<float>(kImageSize) / H, 2);
  stage_mul(intm_4_sub_out_0.data(), H, W, static_cast<float>(kImageSize) / H);
  stage_mul(intm_4_sub_out_1.data(), H, W, static_cast<float>(kImageSize) / H);

  // output CHW order: 4 x HW
  dfl_all_out.resize(static_cast<size_t>(4) * HW);
  for (int p = 0; p < HW; ++p) {
    dfl_all_out[0 * HW + p] = intm_4_add_out_0[p];
    dfl_all_out[1 * HW + p] = intm_4_add_out_1[p];
    dfl_all_out[2 * HW + p] = intm_4_sub_out_0[p];
    dfl_all_out[3 * HW + p] = intm_4_sub_out_1[p];
  }
}

static void postprocess_dfl_predictions(const std::vector<const OutputInfo*>& prediction_tensors,
                                        const std::vector<const OutputInfo*>& dfl_tensors,
                                        std::vector<float>& output_buf,
                                        int num_classes) {
  // Equivalent overall flow to yolov8_detect_model.cpp [3]
  std::vector<float> dfl_out[kNumScales];
  std::vector<float> sigmoid_out[kNumScales];

  std::vector<int> scale_hw(kNumScales, 0);
  int total_grid_points = 0;

  for (int i = 0; i < kNumScales; ++i) {
    int h = static_cast<int>(prediction_tensors[i]->shape[2]);
    int w = static_cast<int>(prediction_tensors[i]->shape[3]);
    scale_hw[i] = h * w;
    total_grid_points += scale_hw[i];

    sigmoid_process(*prediction_tensors[i], sigmoid_out[i], num_classes);
    dfl_process(*dfl_tensors[i], dfl_out[i]);
  }

  std::vector<float> dfl_all_out(static_cast<size_t>(4) * total_grid_points, 0.0f);
  std::vector<float> sigmoid_all_out(static_cast<size_t>(num_classes) * total_grid_points, 0.0f);

  int offset = 0;
  for (int s = 0; s < kNumScales; ++s) {
    int n = scale_hw[s];

    for (int c = 0; c < 4; ++c) {
      std::memcpy(dfl_all_out.data() + c * total_grid_points + offset,
                  dfl_out[s].data() + c * n,
                  sizeof(float) * n);
    }

    for (int c = 0; c < num_classes; ++c) {
      std::memcpy(sigmoid_all_out.data() + c * total_grid_points + offset,
                  sigmoid_out[s].data() + c * n,
                  sizeof(float) * n);
    }

    offset += n;
  }

  output_buf.resize(static_cast<size_t>(4 + num_classes) * total_grid_points);
  std::memcpy(output_buf.data(), dfl_all_out.data(), sizeof(float) * dfl_all_out.size());
  std::memcpy(output_buf.data() + dfl_all_out.size(),
              sigmoid_all_out.data(),
              sizeof(float) * sigmoid_all_out.size());
}

static std::vector<Detection> decode_yolov8_dfl_output(const std::vector<float>& output_buf,
                                                       int total_grid_points,
                                                       int num_classes,
                                                       float conf_thr) {
  std::vector<Detection> dets;
  const int C = 4 + num_classes;

  // output_buf layout is channel-first [C, N], same as yolov8_detect_model.cpp before transpose [3]
  for (int i = 0; i < total_grid_points; ++i) {
    float max_pred = kThresholdOnLogit ? -FLT_MAX : 0.0f;
    int pred_class = -1;

    for (int c = 0; c < num_classes; ++c) {
      float score = output_buf[(4 + c) * total_grid_points + i];
      if (score > max_pred) {
        max_pred = score;
        pred_class = c;
      }
    }

    float probability = max_pred;
    if (pred_class < 0 || probability <= conf_thr) continue;

    float center_x = output_buf[0 * total_grid_points + i];
    float center_y = output_buf[1 * total_grid_points + i];
    float box_w    = output_buf[2 * total_grid_points + i];
    float box_h    = output_buf[3 * total_grid_points + i];

    if (box_w < kMinBoxSize || box_h < kMinBoxSize) continue;

    Detection d;
    d.x1 = center_x - box_w * 0.5f;
    d.y1 = center_y - box_h * 0.5f;
    d.x2 = center_x + box_w * 0.5f;
    d.y2 = center_y + box_h * 0.5f;
    d.score = probability;
    d.class_id = pred_class;
    dets.push_back(d);
  }

  return dets;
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
        float normalized = static_cast<float>(pixel) / 255.0f;
        float q = normalized / qp.scale_factor + static_cast<float>(qp.zero_point);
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

    std::cout << "det[" << i << "] class_id=" << dets[i].class_id
          << " conf=" << conf
          << "% bbox=(" << xmin << "," << ymin
          << "," << xmax << "," << ymax << ")" << std::endl;
    ++printed_dets;

    cv::rectangle(image_to_draw, cv::Point(xmin, ymin), cv::Point(xmax, ymax),
                  cv::Scalar(0, 255, 0), 2);
    cv::putText(image_to_draw, std::to_string(conf) + "%",
                cv::Point(xmin, std::max(0, ymin - 20)),
                cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(0, 255, 0), 1);
    cv::putText(image_to_draw,
            "class: " + std::to_string(dets[i].class_id),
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

  std::vector<const OutputInfo*> prediction_tensors;
  std::vector<const OutputInfo*> dfl_tensors;
  split_output_tensors(output_info, prediction_tensors, dfl_tensors);

  if (prediction_tensors.size() != 3 || dfl_tensors.size() != 3) {
    std::cerr << "Unexpected YOLOv8 output split: prediction_tensors="
              << prediction_tensors.size()
              << " dfl_tensors=" << dfl_tensors.size() << std::endl;
    return;
  }

  int total_grid_points = 0;
  for (int i = 0; i < 3; ++i) {
    int h = static_cast<int>(prediction_tensors[i]->shape[2]);
    int w = static_cast<int>(prediction_tensors[i]->shape[3]);
    total_grid_points += h * w;
  }

  std::vector<float> merged_output;
  postprocess_dfl_predictions(prediction_tensors, dfl_tensors, merged_output, kNumClasses);

  std::vector<Detection> all_dets =
      decode_yolov8_dfl_output(merged_output, total_grid_points, kNumClasses, kConfThreshold);

  std::cout << "Decoded detections before NMS: " << all_dets.size() << std::endl;

  if (all_dets.empty()) {
    std::cout << "Detected objects: 0" << std::endl;
    return;
  }

  std::vector<Detection> final_dets = nms_batched(all_dets, kIouThreshold);

  // reuse your existing draw/save function,
  // but it should print class_id or class name instead of hardcoded "hand"
  draw_and_save_bboxes(final_dets, output_idx);
}
