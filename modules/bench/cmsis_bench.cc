#include "modules/bench/cmsis_bench.h"

#include <cstddef>
#include <cstring>

#include "arm_nnfunctions.h"
#include "modules/voiceprint/voiceprint_model.h"

namespace device_ml::bench {
namespace {

namespace model = device_ml::voiceprint::model;

constexpr uintptr_t kCcm = 0x10000000;
constexpr size_t kMaxActivation = model::kFrames * model::kChannels;  // 150 x 80 upper bound.

struct Scratch {
  int8_t a[kMaxActivation];
  int8_t b[kMaxActivation];
  int8_t c[kMaxActivation];
  int32_t zero_bias[model::kChannels];
  int32_t multiplier[model::kChannels];
  int32_t shift[model::kChannels];
  int8_t buffer[4096];
  int8_t weights[model::kChannels * model::kChannels];
};
static_assert(sizeof(Scratch) <= 64 * 1024, "CCM is 64 KB");

}  // namespace

CmsisBenchResult RunCmsisBench(uint32_t (*cycles)()) {
  auto* s = reinterpret_cast<Scratch*>(kCcm);
  uint32_t seed = 12345;
  for (size_t i = 0; i < kMaxActivation; ++i) {
    seed = seed * 1664525u + 1013904223u;
    s->a[i] = static_cast<int8_t>(seed >> 24);
  }
  for (size_t i = 0; i < model::kChannels; ++i) {
    s->zero_bias[i] = 0;
    s->multiplier[i] = 1 << 30;
    s->shift[i] = -8;  // CMSIS-NN convention: negative is a right shift.
  }
  cmsis_nn_per_channel_quant_params quant = {s->multiplier, s->shift};
  CmsisBenchResult result = {};
  int8_t* x = s->a;
  int8_t* y = s->b;
  size_t time = model::kFrames;
  size_t channels = model::kMels;

  for (size_t i = 0; i < model::kNumLayers; ++i) {
    const model::Layer& layer = model::kLayers[i];
    const size_t out_time = (time + 2 * (model::kTaps / 2) - model::kTaps) / layer.stride + 1;
    // Depthwise along time: NHWC with H = time, W = 1.
    cmsis_nn_dw_conv_params dw = {};
    dw.ch_mult = 1;
    dw.stride = {1, static_cast<int32_t>(layer.stride)};
    dw.padding = {0, static_cast<int32_t>(model::kTaps / 2)};
    dw.dilation = {1, 1};
    dw.activation = {-128, 127};
    cmsis_nn_dims in_dims = {1, static_cast<int32_t>(time), 1, static_cast<int32_t>(channels)};
    cmsis_nn_dims dw_filter = {1, static_cast<int32_t>(model::kTaps), 1, static_cast<int32_t>(channels)};
    cmsis_nn_dims bias_dims = {1, 1, 1, static_cast<int32_t>(channels)};
    cmsis_nn_dims dw_out = {1, static_cast<int32_t>(out_time), 1, static_cast<int32_t>(channels)};
    cmsis_nn_context ctx = {s->buffer, sizeof(s->buffer)};
    uint32_t start = cycles();
    result.status |= arm_depthwise_conv_wrapper_s8(&ctx, &dw, &quant, &in_dims, x, &dw_filter, layer.dw,
                                                   &bias_dims, s->zero_bias, &dw_out, s->c);
    result.depthwise_cycles += cycles() - start;

    // Pointwise 1x1, weights [out][in] in flash, as in our network.
    const size_t out_channels = layer.out_channels;
    cmsis_nn_conv_params pw = {};
    pw.stride = {1, 1};
    pw.padding = {0, 0};
    pw.dilation = {1, 1};
    pw.activation = {layer.relu ? 0 : -128, 127};
    cmsis_nn_dims pw_in = dw_out;
    cmsis_nn_dims pw_filter = {static_cast<int32_t>(out_channels), 1, 1, static_cast<int32_t>(channels)};
    cmsis_nn_dims pw_bias = {1, 1, 1, static_cast<int32_t>(out_channels)};
    cmsis_nn_dims pw_out = {1, static_cast<int32_t>(out_time), 1, static_cast<int32_t>(out_channels)};
    start = cycles();
    result.status |= arm_convolve_1x1_s8_fast(&ctx, &pw, &quant, &pw_in, s->c, &pw_filter, layer.pw, &pw_bias,
                                              layer.bias, &pw_out, y);
    result.pointwise_cycles += cycles() - start;
    start = cycles();
    std::memcpy(s->weights, layer.pw, out_channels * channels);
    result.status |= arm_convolve_1x1_s8_fast(&ctx, &pw, &quant, &pw_in, s->c, &pw_filter, s->weights, &pw_bias,
                                              layer.bias, &pw_out, y);
    result.pointwise_ram_cycles += cycles() - start;

    // Residual add after each block's last layer (layers 3, 6, ..., 15).
    if (i > 0 && i % model::kLayersPerBlock == 0) {
      start = cycles();
      result.status |= arm_elementwise_add_s8(x, y, 0, 1 << 30, -1, 0, 1 << 30, -1, 20, y, 0, 1 << 30, -20, 0,
                                              127, static_cast<int32_t>(out_time * out_channels));
      result.add_cycles += cycles() - start;
    }
    int8_t* t = x;
    x = y;
    y = t;
    time = out_time;
    channels = out_channels;
  }
  return result;
}

}  // namespace device_ml::bench
