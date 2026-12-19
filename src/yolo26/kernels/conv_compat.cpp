#include <dl_kernel.hpp>
#include <cstdint>
#include <cstring>

namespace {
struct ConvSlots {
  uint16_t key;
  const char *body;
  const char *border;
};

// ESP32-S3 rows from ESP-DL v3.3.13 esp-dl/spec/select/Conv.yml.
constexpr ConvSlots kAdditionalSlots[] = {
    {0x0000, "dl_tie728_s8_unaligned_conv2d_11cn", nullptr},
    {0x0021, "dl_tie728_s16_unaligned_conv2d_11cn_bias", nullptr},
    {0x0028, "dl_tie728_s8_unaligned_conv2d_33cn", "dl_tie728_s8_unaligned_conv2d_hwcn"},
    {0x0200, "dl_tie728_s8_conv2d_11cn", nullptr},
    {0x0220, "dl_tie728_s8_conv2d_11cn", nullptr},
    {0x0228, "dl_tie728_s8_conv2d_33cn", "dl_tie728_s8_conv2d_hwcn"},
    {0x0229, "dl_tie728_s16_conv2d_33cn_bias", "dl_tie728_s16_conv2d_hwcn_bias"},
    {0x022c, "dl_tie728_s8_depthwise_conv2d_33c1", "dl_tie728_s8_depthwise_conv2d_hwc1"},
    {0x022d, "dl_tie728_s16_depthwise_conv2d_33c1_bias", "dl_tie728_s16_depthwise_conv2d_hwc1_bias"},
};
}

bool yoloMissingKernel;

extern "C" bool __real__ZN2dl4base14dl_conv_selectEtPPKcS3_S3_(
    uint16_t key, const char **body, const char **border, const char **tail);

extern "C" bool __wrap__ZN2dl4base14dl_conv_selectEtPPKcS3_S3_(
    uint16_t key, const char **body, const char **border, const char **tail) {
  for (const auto &entry : kAdditionalSlots) {
    if (entry.key != key) continue;
    *body = entry.body;
    *border = entry.border;
    *tail = nullptr;
    return true;
  }
  const bool found = __real__ZN2dl4base14dl_conv_selectEtPPKcS3_S3_(key, body, border, tail);
  yoloMissingKernel |= !found;
  return found;
}

#define EXTRA_CONV_KERNELS(X) \
  X(dl_tie728_s8_conv2d_11cn) \
  X(dl_tie728_s8_conv2d_33cn) \
  X(dl_tie728_s8_conv2d_hwcn) \
  X(dl_tie728_s8_unaligned_conv2d_11cn) \
  X(dl_tie728_s8_unaligned_conv2d_33cn) \
  X(dl_tie728_s8_unaligned_conv2d_hwcn) \
  X(dl_tie728_s8_depthwise_conv2d_33c1) \
  X(dl_tie728_s8_depthwise_conv2d_hwc1) \
  X(dl_tie728_s16_conv2d_33cn_bias) \
  X(dl_tie728_s16_conv2d_hwcn_bias) \
  X(dl_tie728_s16_unaligned_conv2d_11cn_bias) \
  X(dl_tie728_s16_depthwise_conv2d_33c1_bias) \
  X(dl_tie728_s16_depthwise_conv2d_hwc1_bias)

#define DECLARE_KERNEL(name) extern "C" void name();
EXTRA_CONV_KERNELS(DECLARE_KERNEL)
#undef DECLARE_KERNEL

extern "C" dl_kernel_erased_t __real_dl_kernel_lookup(const char *name);

extern "C" dl_kernel_erased_t __wrap_dl_kernel_lookup(const char *name) {
  if (!name) return nullptr;
#define LOOK_UP_KERNEL(kernel) if (strcmp(name, #kernel) == 0) return &kernel;
  EXTRA_CONV_KERNELS(LOOK_UP_KERNEL)
#undef LOOK_UP_KERNEL
  const auto kernel = __real_dl_kernel_lookup(name);
  yoloMissingKernel |= kernel == nullptr;
  return kernel;
}
#undef EXTRA_CONV_KERNELS
