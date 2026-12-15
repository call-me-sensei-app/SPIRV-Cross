# Angelo SPIRV-Cross Performance Fork (`angelo/main`)

High-performance, upstream-tracked fork of `KhronosGroup/SPIRV-Cross` optimizing SPIR-V IR parsing and Metal (MSL) / GLSL shader translation speed for iOS, macOS, and cross-platform shader cooking pipelines.

- **`main`**: Pure, untouched mirror of `KhronosGroup/SPIRV-Cross` (`main`) for 1-click GitHub Sync Fork.
- **`angelo/main`** *(default)*: Clean patch stack branched from upstream `41c2648`.

---

## Included Optimizations
- Optimized `ParsedIR` storage and lookup paths (`spirv_cross_parsed_ir.{hpp,cpp}`), container internals (`spirv_cross_containers.hpp`), expression emission (`spirv_cross.cpp`, `spirv_glsl.{hpp,cpp}`), and dedicated CLI allocator (`cli_allocator.cpp`).
- Verified across 7 mobile game-engine HLSL shaders compiled end-to-end through `spirv-opt -O` -> `spirv-cross --msl --msl-version 20400 --msl-ios` -> Apple `xcrun --sdk iphoneos metal -c` (**7/7 PASS**, `1.021×` faster end-to-end MSL translation paired with `call-me-sensei-app/SPIRV-Tools`).

---

## Building

```bash
cmake -G Ninja -S . -B build -DCMAKE_BUILD_TYPE=Release
ninja -C build spirv-cross
```

## Syncing Upstream Fixes

```bash
git remote add upstream https://github.com/KhronosGroup/SPIRV-Cross.git 2>/dev/null || true
git fetch upstream
git checkout main && git merge --ff-only upstream/main && git push origin main
git checkout angelo/main && git rebase upstream/main
```
