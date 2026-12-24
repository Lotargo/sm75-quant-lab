# Krea 2 Turbo v4 · Pre-unlock benchmark

**English** · [Русский](krea2-pre-unlock-20261220-report.ru.md) · [All reports](README.md)

20 December 2026 · RTX 2070 Super Mobile, 8 GB · Windows · driver 616.92 · ComfyUI 0.47.3 · PyTorch 2.13.0+cu130

## End-to-end generation and sampling

Times are in seconds. The first generation includes weight loading. Server startup time is excluded. For the next four frames, we report medians and the range of end-to-end times.

| Variant | First frame | Warm frame | Range | KSampler | Seconds per step¹ | Peak °C |
|:--|--:|--:|--:|--:|--:|--:|
| W4A4 | 24.14 | **16.66** | 16.46–16.87 | 16.06 | 2.007 | 63 |
| INT8 | 36.05 | **24.00** | 23.91–24.22 | 23.36 | 2.920 | 68 |
| FP16 | 61.23 | **43.67** | 42.52–44.78 | 43.02 | 5.377 | 71 |

¹ Median KSampler node time divided by eight. Includes node overhead.

## Repeatability

A separate ComfyUI process was launched for each file with Dynamic VRAM and without third-party nodes. The series ran in order W4A4, INT8 and FP16. The Windows disk cache was retained between series. The GPU operated with automatic clock management. Temperature, clock frequencies, power and total GPU memory usage were recorded at approximately one-second intervals.

The workflow uses 896 × 1152, batch size 1, 8 steps, CFG 1, Euler / simple, denoise 1 and no LoRA. The encoder is Qwen3VL 4B INT8 ConvRot and the VAE is Qwen Image. All runs used the same prompt about a station after the rain. Seed 26000 was used for initial loading, followed by seeds 26001–26004 in sequence. Warm runs reused cached text encoding. Sampling, decoding and image writing were repeated each time.

End-to-end time was obtained from the ComfyUI execution_start and execution_success events. KSampler time was measured via WebSocket from the start of the node to the start of the next node. We verified the workflow, PNG dimensions and pixel hash of every frame. This benchmark measures performance. Image quality is outside its scope.

| File | Size (GB) |
|:--|--:|
| Krea2Turbo18plusv4-W4A4-ConvRot-from-F32.safetensors | 7.54 |
| Krea2Turbo18plusv4-INT8-ConvRot.safetensors | 13.79 |
| Krea2Turbo18plusv4-FP16.safetensors | 24.98 |

FP16 is the name of the existing build. Its header records 24.31 GB of F16 weights and 0.665 GB of F8_E4M3 weights. W4A4 was packed from the F32 version. File information includes size, a checksum covering the header and four samples, and storage data types.

## All frames

The table gives end-to-end times in seconds. The source PNGs embedded the workflow.

| Seed | W4A4 | INT8 | FP16 |
|:--|--:|--:|--:|
| 26000 | 24.136 | 36.052 | 61.229 |
| 26001 | 16.866 | 24.215 | 44.617 |
| 26002 | 16.796 | 23.912 | 44.780 |
| 26003 | 16.461 | 23.954 | 42.722 |
| 26004 | 16.518 | 24.055 | 42.519 |

## PyTorch control test

FP16 matrices resident in VRAM. Four series of 12 operations in each mode. Standard accumulation throughput is the relevant baseline for comparison after the unlock.

| Matrix size | Standard mode (TFLOPS) | FP16 accumulation (TFLOPS) |
|:--|--:|--:|
| 4096² | 27.81 | 50.05 |
| 8192² | 29.00 | 42.00 |

[Measurement summary JSON](pre-unlock.json) · [Paired generation and GEMM control measurements](driver-pairs.json)
