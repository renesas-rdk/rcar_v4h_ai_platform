#include "prepostproc.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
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

// MediaPipe BlazePalm hand detector pre/postprocessing.
//
// Reference: qai_hub_models.models.mediapipe_hand (BlazePalm).
//   - Input  "image":      (1, 3, 256, 256) float32, RGB, [0.0, 1.0]
//   - Output "box_coords": (1, 2944, 18)    raw box + 7 keypoints per anchor
//   - Output "box_scores": (1, 2944, 1)     raw (pre-sigmoid) scores
//
// The detector was trained with aspect-preserving resize_pad (letterbox), so we
// match that here and invert the same transform in postprocess.
//
// 18 = 9 (x, y) pairs per anchor:
//   pair 0     -> box center (xc, yc)
//   pair 1     -> box size   (w, h)        (no anchor offset added)
//   pairs 2-8  -> 7 palm keypoints (x, y)  (wrist, index MCP, middle MCP, ring MCP,
//                                            pinky MCP, thumb CMC, thumb MCP)

namespace {

constexpr int kInputSize = 256;
constexpr int kNumAnchors = 2944;
constexpr int kCoordsPerAnchor = 18;
constexpr int kInputSlots = 4;
constexpr float kScoreClipping = 100.0f;
constexpr float kMinScoreThresh = 0.5f;
constexpr float kNmsIou = 0.3f;

// ROI parameters: must match run_pipeline.py / qai_hub_models.mediapipe_hand.
constexpr float kRoiDxy = 0.5f;     // directional shift toward middle finger (× box width)
constexpr float kRoiScale = 2.5f;   // enlarge palm box to cover full hand
constexpr float kRoiOffsetRad = static_cast<float>(M_PI_2);
constexpr int kKpWrist = 0;
constexpr int kKpMiddleMcp = 2;

struct ImageContext {
  cv::Mat original_image;
  int input_width = 0;
  int input_height = 0;
  // Letterbox parameters for inverse mapping.
  float scale = 1.0f;
  int pad_left = 0;
  int pad_top = 0;
};

std::mutex g_image_mutex;
std::vector<ImageContext> g_image_contexts(kInputSlots);
std::atomic<int> g_filecount{0};

// (xc, yc) of each anchor in normalized [0, 1]. BlazePalm uses
// fixed_anchor_size=true so anchor_w == anchor_h == 1.0 and only the centers
// vary; we therefore only store the centers.
struct AnchorCenter {
  float xc;
  float yc;
};

// SSD anchor configuration for BlazePalm (palm_detection_full, 256x256).
// Reproduces MediaPipe's ssd_anchors_calculator with:
//   num_layers=5, strides=[8,16,32,32,32], aspect_ratios=[1.0],
//   interpolated_scale_aspect_ratio=1.0, fixed_anchor_size=true,
//   min_scale=0.1484375, max_scale=0.75, anchor_offset_xy=0.5.
// Total = 32*32*2 + 16*16*2 + 8*8*6 = 2048 + 512 + 384 = 2944 anchors.
const std::vector<AnchorCenter>& palm_anchors() {
  static const std::vector<AnchorCenter> anchors = [] {
    const std::vector<int> strides = {8, 16, 32, 32, 32};
    const int num_layers = static_cast<int>(strides.size());
    std::vector<AnchorCenter> out;
    out.reserve(kNumAnchors);
    int layer_id = 0;
    while (layer_id < num_layers) {
      int last_same_stride = layer_id;
      int num_anchors_per_loc = 0;
      while (last_same_stride < num_layers &&
             strides[last_same_stride] == strides[layer_id]) {
        // aspect_ratios={1.0} contributes one anchor; interpolated scale
        // contributes one more. fixed_anchor_size discards the actual sizes.
        num_anchors_per_loc += 2;
        ++last_same_stride;
      }
      const int stride = strides[layer_id];
      const int fmap_h = (kInputSize + stride - 1) / stride;
      const int fmap_w = (kInputSize + stride - 1) / stride;
      for (int y = 0; y < fmap_h; ++y) {
        for (int x = 0; x < fmap_w; ++x) {
          const float xc = (x + 0.5f) / static_cast<float>(fmap_w);
          const float yc = (y + 0.5f) / static_cast<float>(fmap_h);
          for (int k = 0; k < num_anchors_per_loc; ++k) {
            out.push_back({xc, yc});
          }
        }
      }
      layer_id = last_same_stride;
    }
    return out;
  }();
  return anchors;
}

float read_as_float(const OutputInfo& oi, int idx) {
  switch (oi.type) {
    case IDP_TYPE_FLOAT:
      return reinterpret_cast<float*>(oi.ptr)[idx];
    case IDP_TYPE_INT8: {
      int8_t value = reinterpret_cast<int8_t*>(oi.ptr)[idx];
      return (static_cast<int>(value) - oi.qp.zero_point) * oi.qp.scale_factor;
    }
    case IDP_TYPE_UINT8: {
      uint8_t value = reinterpret_cast<uint8_t*>(oi.ptr)[idx];
      return (static_cast<int>(value) - oi.qp.zero_point) * oi.qp.scale_factor;
    }
    case IDP_TYPE_INT16: {
      int16_t value = reinterpret_cast<int16_t*>(oi.ptr)[idx];
      return (static_cast<int>(value) - oi.qp.zero_point) * oi.qp.scale_factor;
    }
    default:
      return 0.0f;
  }
}

float stable_sigmoid(float x) {
  // exp() can overflow for large negative x even after the [-100, 100] clip,
  // so split on sign to keep the argument of exp non-positive.
  if (x >= 0.0f) return 1.0f / (1.0f + std::exp(-x));
  const float ex = std::exp(x);
  return ex / (1.0f + ex);
}

struct Detection {
  float score;
  cv::Rect2f box;                  // xyxy in 256x256 letterbox space
  cv::Point2f keypoints[7];        // also in 256x256 letterbox space
};

float iou(const cv::Rect2f& a, const cv::Rect2f& b) {
  const float x1 = std::max(a.x, b.x);
  const float y1 = std::max(a.y, b.y);
  const float x2 = std::min(a.x + a.width, b.x + b.width);
  const float y2 = std::min(a.y + a.height, b.y + b.height);
  const float iw = std::max(0.0f, x2 - x1);
  const float ih = std::max(0.0f, y2 - y1);
  const float inter = iw * ih;
  const float uni = a.width * a.height + b.width * b.height - inter;
  return uni > 0.0f ? inter / uni : 0.0f;
}

std::vector<Detection> non_max_suppression(std::vector<Detection> dets, float iou_thresh) {
  std::sort(dets.begin(), dets.end(),
            [](const Detection& a, const Detection& b) { return a.score > b.score; });
  std::vector<Detection> kept;
  std::vector<char> suppressed(dets.size(), 0);
  for (size_t i = 0; i < dets.size(); ++i) {
    if (suppressed[i]) continue;
    kept.push_back(dets[i]);
    for (size_t j = i + 1; j < dets.size(); ++j) {
      if (suppressed[j]) continue;
      if (iou(dets[i].box, dets[j].box) > iou_thresh) suppressed[j] = 1;
    }
  }
  return kept;
}

// Invert the letterbox transform: 256x256 letterbox space -> original image px.
cv::Point2f invert_letterbox(float x, float y, const ImageContext& ctx) {
  if (ctx.original_image.empty() || ctx.scale <= 0.0f) {
    return cv::Point2f(x, y);
  }
  const float ox = (x - static_cast<float>(ctx.pad_left)) / ctx.scale;
  const float oy = (y - static_cast<float>(ctx.pad_top)) / ctx.scale;
  return cv::Point2f(
      std::clamp(ox, 0.0f, static_cast<float>(ctx.original_image.cols - 1)),
      std::clamp(oy, 0.0f, static_cast<float>(ctx.original_image.rows - 1)));
}

// Rotated ROI corners for one detection, in the same coordinate frame as
// `box_xyxy` and `kps_xy`. Returns 4 points ordered TL, BL, TR, BR, matching
// qai_hub_models' compute_box_corners_with_rotation.
std::array<cv::Point2f, 4> compute_roi_corners(const cv::Rect2f& box_xyxy,
                                               const cv::Point2f* kps_xy) {
  const float xc0 = box_xyxy.x + 0.5f * box_xyxy.width;
  const float yc0 = box_xyxy.y + 0.5f * box_xyxy.height;
  const float w0 = box_xyxy.width;
  const float h0 = box_xyxy.height;

  const cv::Point2f& wrist = kps_xy[kKpWrist];
  const cv::Point2f& middle = kps_xy[kKpMiddleMcp];
  const float theta = std::atan2(wrist.y - middle.y, wrist.x - middle.x) - kRoiOffsetRad;

  const float dx = middle.x - wrist.x;
  const float dy = middle.y - wrist.y;
  const float vec_len = std::hypot(dx, dy) + 1e-9f;
  const float xc = xc0 + kRoiDxy * w0 * dx / vec_len;
  const float yc = yc0 + kRoiDxy * w0 * dy / vec_len;

  const float hw = 0.5f * w0 * kRoiScale;
  const float hh = 0.5f * h0 * kRoiScale;

  // Unit-square corners: TL, BL, TR, BR.
  const float ux[4] = {-1.f, -1.f, 1.f, 1.f};
  const float uy[4] = {-1.f, 1.f, -1.f, 1.f};
  const float c = std::cos(theta);
  const float s = std::sin(theta);
  std::array<cv::Point2f, 4> out;
  for (int i = 0; i < 4; ++i) {
    const float px = ux[i] * hw;
    const float py = uy[i] * hh;
    out[i].x = c * px - s * py + xc;
    out[i].y = s * px + c * py + yc;
  }
  return out;
}

void save_annotated_image(const cv::Mat& image) {
  const std::string output_dir = "/home/root/output_images/";
  if (!std::filesystem::exists(output_dir)) {
    std::filesystem::create_directories(output_dir);
  }
  const int filecount = ++g_filecount;
  std::stringstream filename;
  filename << output_dir << "palm_detections_" << std::setw(4) << std::setfill('0')
           << filecount << ".jpg";
  if (!cv::imwrite(filename.str(), image)) {
    std::cerr << "Error: could not save image " << filename.str() << std::endl;
  } else {
    std::cout << "Saved annotated image: " << filename.str() << std::endl;
  }
}

}  // namespace

void preprocess_input(const char* model_name, const int input_idx, void* input,
                      tvm::runtime::ShapeTuple shape, IndependentType dtype,
                      const char* path_to_input_file,
                      const quantization_parameters& qp) {
  (void)model_name;
  (void)dtype;

  const int channels = shape[1];
  const int height = shape[2];
  const int width = shape[3];

  std::cout << "Loading image: " << path_to_input_file << std::endl;
  std::cout << "Input shape: " << channels << "x" << height << "x" << width << std::endl;
  std::cout << "Input dtype: " << dtype << ", scale=" << qp.scale_factor
            << ", zero_point=" << qp.zero_point << std::endl;

  cv::Mat bgr = cv::imread(path_to_input_file);
  if (bgr.empty()) {
    std::cerr << "Error: could not read image " << path_to_input_file << std::endl;
    return;
  }

  // Letterbox: aspect-preserving resize + center pad with zeros. Matches
  // MediaPipe's resize_pad and the Python reference (preprocess.py / run_pipeline.py).
  const int src_h = bgr.rows;
  const int src_w = bgr.cols;
  const float scale =
      static_cast<float>(width) / static_cast<float>(std::max(src_h, src_w));
  const int new_h = static_cast<int>(std::round(src_h * scale));
  const int new_w = static_cast<int>(std::round(src_w * scale));
  const int pad_top = (height - new_h) / 2;
  const int pad_left = (width - new_w) / 2;

  cv::Mat rgb;
  cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);

  cv::Mat resized;
  cv::resize(rgb, resized, cv::Size(new_w, new_h), 0, 0, cv::INTER_LINEAR);

  cv::Mat canvas = cv::Mat::zeros(height, width, resized.type());
  resized.copyTo(canvas(cv::Rect(pad_left, pad_top, new_w, new_h)));

  {
    std::lock_guard<std::mutex> lock(g_image_mutex);
    if (input_idx >= 0) {
      const int slot = input_idx % kInputSlots;
      if (slot < static_cast<int>(g_image_contexts.size())) {
        g_image_contexts[slot].original_image = bgr.clone();
        g_image_contexts[slot].input_width = width;
        g_image_contexts[slot].input_height = height;
        g_image_contexts[slot].scale = scale;
        g_image_contexts[slot].pad_left = pad_left;
        g_image_contexts[slot].pad_top = pad_top;
      }
    }
  }

  cv::Mat float_image;
  canvas.convertTo(float_image, CV_32FC3, 1.0 / 255.0);

  int8_t* dst = reinterpret_cast<int8_t*>(input);
  for (int c = 0; c < channels; ++c) {
    for (int h = 0; h < height; ++h) {
      for (int w = 0; w < width; ++w) {
        const float pixel = float_image.at<cv::Vec3f>(h, w)[c];
        float quantized = pixel / qp.scale_factor + static_cast<float>(qp.zero_point);
        int q = static_cast<int>(std::round(quantized));
        q = std::max(-128, std::min(127, q));
        dst[c * height * width + h * width + w] = static_cast<int8_t>(q);
      }
    }
  }
}

void postprocess_output(const char* model_name, std::vector<OutputInfo>& output_info) {
  if (output_info.size() < 2) {
    std::cerr << "BlazePalm expected 2 outputs (box_coords, box_scores), got "
              << output_info.size() << std::endl;
    return;
  }
  std::cout << "Model name: " << model_name << std::endl;

  // Identify the coords tensor (size 2944*18) vs scores tensor (size 2944) by
  // shape, because the runtime is not guaranteed to deliver them in declared order.
  int coords_idx = 0, scores_idx = 1;
  auto numel = [](const OutputInfo& oi) {
    int n = 1;
    for (int d : oi.shape) n *= d;
    return n;
  };
  if (numel(output_info[0]) < numel(output_info[1])) {
    coords_idx = 1;
    scores_idx = 0;
  }
  const OutputInfo& coords = output_info[coords_idx];
  const OutputInfo& scores = output_info[scores_idx];

  // print shape and dtype info for debugging
  std::cout << "Output[coords] shape: (";
  for (size_t i = 0; i < coords.shape.size(); ++i) {
    std::cout << coords.shape[i] << (i + 1 < coords.shape.size() ? ", " : "");
  }
  std::cout << ") dtype: " << coords.type << std::endl;
  std::cout << "Output[scores] shape: (";
  for (size_t i = 0; i < scores.shape.size(); ++i) {
    std::cout << scores.shape[i] << (i + 1 < scores.shape.size() ? ", " : "");
  }
  std::cout << ") dtype: " << scores.type << std::endl;

  if (numel(coords) != kNumAnchors * kCoordsPerAnchor) {
    std::cerr << "Unexpected box_coords size: " << numel(coords) << " (want "
              << kNumAnchors * kCoordsPerAnchor << ")" << std::endl;
    return;
  }
  if (numel(scores) != kNumAnchors) {
    std::cerr << "Unexpected box_scores size: " << numel(scores) << " (want "
              << kNumAnchors << ")" << std::endl;
    return;
  }

  const auto& anchors = palm_anchors();
  std::vector<Detection> raw_dets;
  raw_dets.reserve(64);

  for (int i = 0; i < kNumAnchors; ++i) {
    float s = read_as_float(scores, i);
    s = std::clamp(s, -kScoreClipping, kScoreClipping);
    s = stable_sigmoid(s);
    if (s < kMinScoreThresh) continue;

    const float ax = anchors[i].xc * kInputSize;
    const float ay = anchors[i].yc * kInputSize;

    const int base = i * kCoordsPerAnchor;
    const float cx = read_as_float(coords, base + 0) + ax;
    const float cy = read_as_float(coords, base + 1) + ay;
    const float w = read_as_float(coords, base + 2);
    const float h = read_as_float(coords, base + 3);

    Detection det;
    det.score = s;
    det.box = cv::Rect2f(cx - 0.5f * w, cy - 0.5f * h, w, h);
    for (int k = 0; k < 7; ++k) {
      const float kx = read_as_float(coords, base + 4 + 2 * k) + ax;
      const float ky = read_as_float(coords, base + 5 + 2 * k) + ay;
      det.keypoints[k] = cv::Point2f(kx, ky);
    }
    raw_dets.push_back(det);
  }

  const std::vector<Detection> dets = non_max_suppression(std::move(raw_dets), kNmsIou);
  std::cout << "Palm detections kept after NMS: " << dets.size() << std::endl;

  const int output_idx = coords.global_idx;
  ImageContext ctx;
  cv::Mat annotated;
  {
    std::lock_guard<std::mutex> lock(g_image_mutex);
    if (output_idx >= 0) {
      const int slot = output_idx % kInputSlots;
      if (slot < static_cast<int>(g_image_contexts.size())) {
        ctx = g_image_contexts[slot];
        annotated = ctx.original_image.clone();
      }
    }
  }
  if (annotated.empty()) {
    std::cerr << "No cached input image available for output index " << output_idx << std::endl;
    return;
  }

  for (const auto& det : dets) {
    const cv::Point2f tl = invert_letterbox(det.box.x, det.box.y, ctx);
    const cv::Point2f br = invert_letterbox(det.box.x + det.box.width,
                                            det.box.y + det.box.height, ctx);
    cv::rectangle(annotated, tl, br, cv::Scalar(0, 255, 0), 2);
    std::stringstream label;
    label << std::fixed << std::setprecision(2) << "palm " << det.score;
    cv::putText(annotated, label.str(), tl + cv::Point2f(2, -4), cv::FONT_HERSHEY_SIMPLEX, 0.5,
                cv::Scalar(0, 255, 0), 1);
    cv::Point2f kps_orig[7];
    for (int k = 0; k < 7; ++k) {
      kps_orig[k] = invert_letterbox(det.keypoints[k].x, det.keypoints[k].y, ctx);
      cv::circle(annotated, kps_orig[k], 3, cv::Scalar(0, 0, 255), -1);
    }

    // Rotated ROI polygon (matches run_pipeline.py magenta diamond).
    const cv::Rect2f box_orig(tl, br);
    const auto roi = compute_roi_corners(box_orig, kps_orig);
    // roi order is TL, BL, TR, BR. Draw it as TL-TR-BR-BL polygon.
    const cv::Point2f poly_f[4] = {roi[0], roi[2], roi[3], roi[1]};
    cv::Point poly_i[4];
    for (int k = 0; k < 4; ++k) {
      poly_i[k] = cv::Point(cvRound(poly_f[k].x), cvRound(poly_f[k].y));
    }
    const cv::Point* pts_ptr = poly_i;
    int npts = 4;
    cv::polylines(annotated, &pts_ptr, &npts, 1, /*isClosed=*/true,
                  cv::Scalar(255, 0, 255), 2);

    std::cout << "  score=" << det.score << " box=(" << tl.x << "," << tl.y << ")-(" << br.x
              << "," << br.y << ")" << std::endl;
  }

  save_annotated_image(annotated);
}
