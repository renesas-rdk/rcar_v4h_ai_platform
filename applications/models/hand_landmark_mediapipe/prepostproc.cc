#include "prepostproc.h"

#include <algorithm>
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

namespace {

struct ImageContext {
  cv::Mat original_image;
  int input_width = 0;
  int input_height = 0;
};

std::mutex g_image_mutex;
std::vector<ImageContext> g_image_contexts(8);
std::atomic<int> g_filecount{0};
constexpr int kInputSlots = 4;
constexpr int kNumKeypoints = 21;
constexpr float kDrawThreshold = 0.1f;

const int kHandConnections[][2] = {
    {0, 1},   {1, 2},   {2, 3},   {3, 4},   {0, 5},   {5, 6},   {6, 7},
    {7, 8},   {5, 9},   {9, 10},  {10, 11}, {11, 12}, {9, 13},  {13, 14},
    {14, 15}, {15, 16}, {13, 17}, {17, 18}, {18, 19}, {19, 20}, {0, 17},
};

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

cv::Point2f map_coordinates_to_original(float x, float y, const ImageContext& context) {
  if (context.original_image.empty() || context.input_width <= 0 || context.input_height <= 0) {
    return cv::Point2f(x, y);
  }

  const float scale_x =
      static_cast<float>(context.original_image.cols) / static_cast<float>(context.input_width);
  const float scale_y =
      static_cast<float>(context.original_image.rows) / static_cast<float>(context.input_height);

  const float mapped_x =
      std::max(0.0f, std::min(x * scale_x, static_cast<float>(context.original_image.cols - 1)));
  const float mapped_y =
      std::max(0.0f, std::min(y * scale_y, static_cast<float>(context.original_image.rows - 1)));
  return cv::Point2f(mapped_x, mapped_y);
}

void save_annotated_image(const cv::Mat& image) {
  const std::string output_dir = "/home/root/output_images/";
  if (!std::filesystem::exists(output_dir)) {
    std::filesystem::create_directories(output_dir);
  }

  const int filecount = ++g_filecount;
  std::stringstream filename;
  filename << output_dir << "mediapipe_landmarks_" << std::setw(4) << std::setfill('0')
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

  {
    std::lock_guard<std::mutex> lock(g_image_mutex);
    if (input_idx >= 0) {
      const int slot = input_idx % kInputSlots;
      if (slot < static_cast<int>(g_image_contexts.size())) {
        g_image_contexts[slot].original_image = bgr.clone();
        g_image_contexts[slot].input_width = width;
        g_image_contexts[slot].input_height = height;
      }
    }
  }

  cv::Mat rgb;
  cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);

  cv::Mat resized;
  cv::resize(rgb, resized, cv::Size(width, height), 0, 0, cv::INTER_LINEAR);

  cv::Mat float_image;
  resized.convertTo(float_image, CV_32FC3, 1.0 / 255.0);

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
  if (output_info.empty()) {
    std::cerr << "No output tensors received from model" << std::endl;
    return;
  }

  std::cout << "Model name: " << model_name << std::endl;
  std::cout << "Received " << output_info.size() << " outputs." << std::endl;

  if (output_info.size() < 3) {
    std::cerr << "Expected at least 3 output tensors, got " << output_info.size() << std::endl;
    return;
  }

  const OutputInfo& landmarks_tensor = output_info[0];
  const int landmark_values = static_cast<int>(landmarks_tensor.shape.empty() ? 0 : 1);
  (void)landmark_values;

  int total_values = 1;
  for (int dim : landmarks_tensor.shape) {
    total_values *= dim;
  }

  if (total_values < kNumKeypoints * 3) {
    std::cerr << "Unexpected landmarks tensor size: " << total_values << std::endl;
    return;
  }

  float confidence = 0.0f;
  if (!output_info[1].shape.empty()) {
    confidence = read_as_float(output_info[1], 0);
  }

  float handedness = 0.5f;
  if (!output_info[2].shape.empty()) {
    handedness = read_as_float(output_info[2], 0);
  }

  const int output_idx = output_info[0].global_idx;
  ImageContext image_context;
  cv::Mat annotated_image;
  {
    std::lock_guard<std::mutex> lock(g_image_mutex);
    if (output_idx >= 0) {
      const int slot = output_idx % kInputSlots;
      if (slot < static_cast<int>(g_image_contexts.size())) {
        image_context = g_image_contexts[slot];
        annotated_image = image_context.original_image.clone();
      }
    }
  }

  if (annotated_image.empty()) {
    std::cerr << "No cached input image available for output index " << output_idx << std::endl;
    return;
  }

  std::vector<cv::Point> keypoints;
  keypoints.reserve(kNumKeypoints);

  for (int i = 0; i < kNumKeypoints; ++i) {
    float x = read_as_float(landmarks_tensor, i * 3);
    float y = read_as_float(landmarks_tensor, i * 3 + 1);
    const float z = read_as_float(landmarks_tensor, i * 3 + 2);

    if (x <= 1.0f && y <= 1.0f) {
      x *= static_cast<float>(image_context.input_width);
      y *= static_cast<float>(image_context.input_height);
    }

    const cv::Point2f mapped = map_coordinates_to_original(x, y, image_context);
    keypoints.emplace_back(static_cast<int>(std::round(mapped.x)),
                           static_cast<int>(std::round(mapped.y)));

    std::cout << "Keypoint " << i << ": (" << mapped.x << ", " << mapped.y << "), z=" << z
              << std::endl;
  }

  for (const auto& connection : kHandConnections) {
    const cv::Point& p0 = keypoints[connection[0]];
    const cv::Point& p1 = keypoints[connection[1]];
    cv::line(annotated_image, p0, p1, cv::Scalar(255, 0, 0), 2);
  }

  for (int i = 0; i < static_cast<int>(keypoints.size()); ++i) {
    cv::circle(annotated_image, keypoints[i], 3, cv::Scalar(0, 255, 0), -1);
    cv::putText(annotated_image, std::to_string(i), keypoints[i] + cv::Point(4, -4),
                cv::FONT_HERSHEY_SIMPLEX, 0.35, cv::Scalar(0, 255, 255), 1);
  }

  std::stringstream label;
  label << std::fixed << std::setprecision(3) << "conf=" << confidence << " "
        << (handedness > 0.5f ? "Right" : "Left");
  cv::putText(annotated_image, label.str(), cv::Point(10, 24), cv::FONT_HERSHEY_SIMPLEX, 0.7,
              cv::Scalar(0, 255, 0), 2);

  if (confidence < kDrawThreshold) {
    std::cout << "Landmark confidence below draw threshold: " << confidence << std::endl;
  }

  std::cout << "Hand detection: confidence=" << confidence << ", handedness=" << handedness
            << " (" << (handedness > 0.5f ? "Right" : "Left") << " hand)" << std::endl;

  save_annotated_image(annotated_image);
}
