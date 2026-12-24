# Krea 2 Turbo v4 · ConvRot W4A8

**English** · [Русский](krea2-w4a8-20261220-report.ru.md) · [All reports](README.md)

20 December 2026 · RTX 2070 Super Mobile, 8 GB · GSP and UEFI unlock active · 896 × 1152, 8 steps, Euler / simple, CFG 1, FP16 VAE.

The W4 weights and scales were copied unchanged from W4A4. The metadata for 256 layers was switched to the standard comfy-kitchen `linear_dtype=int8` mode. During inference on Turing, W4 is temporarily unpacked into INT8, activations are quantized to INT8, and INT8 GEMM is used.

The model is 7.54 GB. The first frame took 29.783 s. The median for four warm frames was 24.575 s. KSampler took 23.942 s. Peak VRAM was 7295 MiB.

## MLP on a recorded Krea activation

| Mode | Median (ms) | Relative RMSE against FP16 |
|---|---:|---:|
| FP16 | 57.209 | 0.000% |
| W4A4 | 20.095 | 4.426% |
| W4A8 | 39.636 | 2.655% |
| INT8 | 44.337 | 0.246% |

## Images

| Seed | End-to-end time |
|---|---:|
| 26000 | 29.783 s |
| 26001 | 23.959 s |
| 26002 | 24.214 s |
| 26003 | 24.935 s |
| 26004 | 25.452 s |

End-to-end performance is comparable to INT8 ConvRot at a smaller file size. The generated images differ from FP16 at the pixel level, and the MLP error is lower than for W4A4. A broader image-quality assessment requires separate measurements. We initially retained the experimental checkpoint. Following the comparison of the native weight modes on 21 December, we removed the derived W4A8 file and kept the original F32 weights, the W4A4 conversion and the measurement records.
