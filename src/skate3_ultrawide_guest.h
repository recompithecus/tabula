#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <mutex>

#include <rex/cvar.h>
#include <rex/graphics/native_guest_renderer.h>

// Guest-side display-aspect support: the native renderer draws true frames
// at the display aspect (wide or tall guest output + Hor+/Vert+ projection),
// but the game's own CPU culling still tests against its 16:9 view frustum
// and would drop content at the new screen edges before it ever reaches the
// renderer. The frustum patch scope below is injected into the recompiled
// cull routine (see cmake/ApplySkate3CodegenPatches.cmake) and widens the
// cull planes in guest memory to match the reshaped view: left/right for a
// wider display, top/bottom for a taller one.

inline double Skate3UltrawideTargetAspect() {
  return std::clamp(rex::cvar::Query<double>("skate3_display_aspect"), 1.0, 8.0);
}

inline bool Skate3UltrawideHasExpandedTargetAspect() {
  if (!rex::cvar::Query<bool>("skate3_match_display") ||
      !rex::graphics::IsNativeGuestOutputActive()) {
    return false;
  }

  const double aspect = rex::cvar::Query<double>("skate3_display_aspect");
  return aspect > 0.0 && std::abs(aspect - (16.0 / 9.0)) > 0.01;
}

inline bool Skate3UltrawideShouldWidenGameCullFrustum(u8* base, uint32_t cull_block) {
  // Every cull block reaching the vectorized cull job gets its side planes
  // widened: DoFrustumCulling reads them unconditionally, including blocks
  // with no extra cull volumes (the word at +5260); gating on that count
  // left 16:9 culling holes at the frame edges in the areas whose blocks
  // carry none. Over-inclusion is safe (a few extra submitted meshes); the
  // plane sanity checks below still veto implausible data.
  (void)base;
  return cull_block != 0 && Skate3UltrawideHasExpandedTargetAspect() &&
         rex::cvar::Query<bool>("skate3_widen_game_frustum");
}

struct Skate3UltrawideGameFrustumPatchScope {
  Skate3UltrawideGameFrustumPatchScope(PPCContext& ctx_, u8* base_, uint32_t cull_block)
      : ctx(ctx_), base(base_) {
    if (!Skate3UltrawideShouldWidenGameCullFrustum(base, cull_block)) {
      return;
    }

    const double target_aspect = Skate3UltrawideTargetAspect();
    // Each pair's side component is scaled by s < 1, which multiplies the
    // tangent of that axis' half-angle by 1/s.
    const float side_scale = float(std::min(1.0, (16.0 / 9.0) / target_aspect));
    const float vert_scale = float(std::min(1.0, target_aspect / (16.0 / 9.0)));

    block = cull_block;
    // Several cull worker threads run the same block concurrently. One
    // shared cache under one lock makes sure a plane set the game wrote is
    // widened exactly once; per-thread caches each re-widened planes
    // another thread had already widened, compounding the scale until the
    // pair collapsed onto the near plane (no culling on that axis at all).
    std::lock_guard<std::mutex> lock(CacheMutex());
    WidenPair(kLeftPlaneOffset, kRightPlaneOffset, side_scale);
    WidenPair(kTopPlaneOffset, kBottomPlaneOffset, vert_scale);
  }

  ~Skate3UltrawideGameFrustumPatchScope() = default;

  Skate3UltrawideGameFrustumPatchScope(const Skate3UltrawideGameFrustumPatchScope&) = delete;
  Skate3UltrawideGameFrustumPatchScope& operator=(const Skate3UltrawideGameFrustumPatchScope&) =
      delete;

 private:
  using Plane = std::array<float, 4>;
  using PlaneBits = std::array<uint32_t, 4>;

  struct WidenedPlaneCache {
    uint32_t block = 0;
    uint32_t first_offset = 0;
    std::array<PlaneBits, 2> original{};
    std::array<PlaneBits, 2> widened{};
    float scale = 1.0f;
    bool valid = false;
  };

  // Six cull planes, 16 bytes each, from +5152 (see the cull routine's
  // plane loads): left, right, top, bottom, near, far. Identified from a
  // live 16:9 block: 5152/5168 normals 80 deg apart (100 deg horizontal
  // FOV), 5184/5200 113 deg apart (67 deg vertical FOV; tan ratio 1.78),
  // 5216/5232 opposite (near, and far with the large distance).
  static constexpr uint32_t kLeftPlaneOffset = 5152;
  static constexpr uint32_t kRightPlaneOffset = 5168;
  static constexpr uint32_t kTopPlaneOffset = 5184;
  static constexpr uint32_t kBottomPlaneOffset = 5200;

  static std::mutex& CacheMutex() {
    static std::mutex mutex;
    return mutex;
  }

  void WidenPair(uint32_t offset_a, uint32_t offset_b, float scale) {
    if (!(scale > 0.0f && scale < 0.999f)) {
      return;
    }

    const PlaneBits current_a = LoadPlaneBits(offset_a);
    const PlaneBits current_b = LoadPlaneBits(offset_b);

    WidenedPlaneCache& cache = CacheFor(offset_a);
    if (cache.valid && cache.scale == scale && current_a == cache.widened[0] &&
        current_b == cache.widened[1]) {
      return;
    }

    cache.original[0] = current_a;
    cache.original[1] = current_b;

    const Plane a = LoadPlane(offset_a);
    const Plane b = LoadPlane(offset_b);
    Plane widened_a{};
    Plane widened_b{};
    for (size_t i = 0; i < a.size(); ++i) {
      const float center = (a[i] + b[i]) * 0.5f;
      const float side = (a[i] - b[i]) * 0.5f * scale;
      widened_a[i] = center + side;
      widened_b[i] = center - side;
    }

    if (!NormalizePlane(widened_a) || !NormalizePlane(widened_b)) {
      return;
    }

    StorePlane(offset_a, widened_a);
    StorePlane(offset_b, widened_b);
    cache.widened[0] = LoadPlaneBits(offset_a);
    cache.widened[1] = LoadPlaneBits(offset_b);
    cache.scale = scale;
    cache.valid = true;
  }

  float LoadFloat(uint32_t address) const {
    PPCRegister value{};
    value.u32 = REX_LOAD_U32(address);
    return value.f32;
  }

  void StoreFloat(uint32_t address, float number) const {
    PPCRegister value{};
    value.f32 = number;
    REX_STORE_U32(address, value.u32);
  }

  Plane LoadPlane(uint32_t offset) const {
    Plane plane{};
    for (uint32_t i = 0; i < plane.size(); ++i) {
      plane[i] = LoadFloat(block + offset + i * 4);
    }
    return plane;
  }

  void StorePlane(uint32_t offset, const Plane& plane) const {
    for (uint32_t i = 0; i < plane.size(); ++i) {
      StoreFloat(block + offset + i * 4, plane[i]);
    }
  }

  PlaneBits LoadPlaneBits(uint32_t offset) const {
    PlaneBits plane{};
    for (uint32_t i = 0; i < plane.size(); ++i) {
      plane[i] = REX_LOAD_U32(block + offset + i * 4);
    }
    return plane;
  }

  WidenedPlaneCache& CacheFor(uint32_t first_offset) {
    // Guarded by CacheMutex().
    static std::array<WidenedPlaneCache, 32> cache_entries{};
    WidenedPlaneCache* empty = nullptr;
    for (WidenedPlaneCache& entry : cache_entries) {
      if (entry.valid && entry.block == block && entry.first_offset == first_offset) {
        return entry;
      }
      if (!entry.valid && !empty) {
        empty = &entry;
      }
    }

    WidenedPlaneCache& entry =
        empty ? *empty : cache_entries[(block + first_offset) % cache_entries.size()];
    entry = {};
    entry.block = block;
    entry.first_offset = first_offset;
    return entry;
  }

  static bool NormalizePlane(Plane& plane) {
    const float length =
        std::sqrt(plane[0] * plane[0] + plane[1] * plane[1] + plane[2] * plane[2]);
    if (!(length > 0.00001f) || !std::isfinite(length)) {
      return false;
    }

    const float inv_length = 1.0f / length;
    for (float& value : plane) {
      value *= inv_length;
      if (!std::isfinite(value)) {
        return false;
      }
    }
    return true;
  }

  uint32_t block = 0;
  PPCContext& ctx;
  u8* base = nullptr;
};
