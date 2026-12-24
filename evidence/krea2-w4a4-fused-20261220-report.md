# W4A4 CUDA fusion on RTX 2070 Super Mobile

**English** · [Русский](krea2-w4a4-fused-20261220-report.ru.md) · [All reports](README.md)

20 December 2026. SM75, driver 616.92, GSP and nv-uefi-unlocker active. ComfyUI 0.47.3, comfy-kitchen 0.2.42, PyTorch 2.13.0+cu130. Krea2Turbo18plusv4-W4A4-ConvRot-from-F32.safetensors, 896 × 1152, 8 steps, Euler / simple, CFG 1, same encoder and VAE as the previous benchmark.

## End-to-end generation

One cold frame and four warm frames for each mode, in separate ComfyUI processes. The table shows warm medians. Windows file cache was not cleared between modes.

| Mode | First frame (s) | Warm frame (s) | KSampler (s) | Warm time reduction | Exact RGB matches | Peak temperature |
|---|---:|---:|---:|---:|---:|---:|
| BASE | 25.456 | 16.755 | 16.169 | 0.00% | 5/5 | 65 °C |
| FUSED | 21.133 | 16.491 | 15.877 | 1.57% | 5/5 | 68 °C |
| ROTATE | 20.087 | 15.724 | 15.124 | 6.15% | 0/5 | 68 °C |

## Implementation

- BASE uses the installed CUDA backend.
- FUSED shares the ConvRot + INT4 quantization result across the four attention projections and across the two SwiGLU projections. The cache exists for a single forward call. A native SM75 CUDA kernel combines SiLU and multiplication, preserving FP16 rounding.
- ROTATE additionally replaces the 16384-feature down projection activation rotation and INT4 pack (old cuBLAS matmul + quantize fallback) with a single warp-based CUDA FHT + quantization kernel. The FP32 butterfly changes accumulation order.
- The original installed ComfyUI and comfy-kitchen files remain intact. The isolated launcher enables the experimental paths only for guarded inference on Krea 2 W4A4 without weight or input hooks.

## Microbenchmark using recorded Krea activation

4074 × 16384. CUDA-event medians of 12 measured samples after three warm-ups.

| Operation | Existing (ms) | Experimental (ms) |
|---|---:|---:|
| SiLU + multiplication | 1.739 | 1.681 |
| Hadamard rotation + rowwise INT4 | 1.770 | 1.068 |
| SiLU, multiplication, rotation, INT4 | 3.492 | 3.302 |

FUSED generated identical RGB pixels in all five pairs. ROTATE generated different images in all five pairs. Both images at seed 26003 preserve the station prompt and differ visibly in composition. Numerical divergence does not directly measure image quality. A second staged FP16 warp-shuffle prototype was slower than the existing kernel on the recorded 6144-feature input and also differed in INT4 packed values. This prototype was excluded from the generation runs.

## Historical reproduction setup

The original local experiment used Visual Studio 2022 and CUDA 13.0 to run `build.cmd`, followed by `run.py` in the ComfyUI Python environment. The local script starts isolated loopback servers and drives all three modes. These scripts are specific to the original lab and are not included here.

## Data

[Generation measurements JSON](w4a4-fusion.json)

| Seed | Baseline | FUSED | ROTATE |
|---|---|---|---|
| 26000 | 25.456s | 21.133s | 20.087s |
| 26001 | 16.700s | 16.438s | 15.603s |
| 26002 | 16.744s | 16.544s | 15.576s |
| 26003 | 16.765s | 16.693s | 15.845s |
| 26004 | 16.834s | 16.391s | 15.961s |

## Experimental outcome

We retained the results for further research. ROTATE remained a laboratory experiment because, at equal seeds, it changes the generated images. The optimization target in this study was to preserve those images. Conservative FUSED also remained in the laboratory.
