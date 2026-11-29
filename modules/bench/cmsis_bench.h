// Times Arm CMSIS-NN's int8 kernels on the TCS network's exact layer shapes
// and weights, for comparison with our own kernels (modules/voiceprint). Not
// bit-exact with our network: CMSIS-NN's requantization differs, and timing
// does not depend on the multipliers. Scratch data lives in CCM RAM.
#pragma once

#include <cstdint>

namespace device_ml::bench {

struct CmsisBenchResult {
  uint32_t depthwise_cycles;  // All 16 depthwise layers.
  uint32_t pointwise_cycles;  // All 16 pointwise (1x1) layers.
  uint32_t add_cycles;        // The 5 residual adds.
  // Pointwise again, each layer's weights first copied to RAM (copy timed), as
  // our own kernels do.
  uint32_t pointwise_ram_cycles;
  int32_t status;             // 0 if every CMSIS-NN call returned success.
};

// `cycles` returns the DWT cycle counter.
CmsisBenchResult RunCmsisBench(uint32_t (*cycles)());

}  // namespace device_ml::bench
