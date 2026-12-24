# Krea 2 Turbo v4 · Before and after nv-uefi-unlocker

**English** · [Русский](krea2-post-unlock-20261220-paired-report.ru.md) · [All reports](README.md)

20 December 2026 · RTX 2070 Super Mobile, 8 GB · Windows 11 · driver 616.92 · ComfyUI 0.47.3 · PyTorch 2.13.0+cu130

## Generation performance

896 × 1152, 8 steps, CFG 1, Euler / simple. Five frames per mode, including four warm frames. Median end-to-end job and KSampler times in seconds.

| Variant | First frame before | First frame after | Warm frame before | Warm frame after | Time reduction | KSampler before / after |
|:--|--:|--:|--:|--:|--:|--:|
| FP16 | 61.23 | 48.31 | 43.67 | 33.10 | 24.2% | 43.02 / 32.47 |
| INT8 | 36.05 | 32.60 | 24.00 | 23.71 | 1.2% | 23.36 / 23.13 |
| W4A4 | 24.14 | 24.38 | 16.66 | 16.21 | 2.7% | 16.06 / 15.64 |

We saw the largest reduction in FP16 generation time. Both ConvRot variants were already faster before the unlock than FP16 was afterwards. Under the new configuration, INT8 and W4A4 took 28.4% and 51.0% less time than FP16, respectively.

![GEMM throughput and image generation time](../charts/driver-unlock.png)

## FP16 GEMM control test

| Matrix size | Legacy, before GSP | GSP before unlock | GSP after unlock | Gain over GSP before unlock |
|:--|--:|--:|--:|--:|
| 4096² | 27.81 TFLOPS | 28.34 TFLOPS | 38.95 TFLOPS | 37.4% |
| 8192² | 29.00 TFLOPS | 28.29 TFLOPS | 39.78 TFLOPS | 40.6% |

## Temperature, timing variability and image equality

| Variant | Range before (s) | Range after (s) | Peak temperature before / after | Exact RGB matches |
|:--|--:|--:|--:|--:|
| FP16 | 42.52–44.78 | 32.84–33.37 | 71 / 71 °C | 5/5 |
| INT8 | 23.91–24.22 | 23.66–23.76 | 68 / 68 °C | 5/5 |
| W4A4 | 16.46–16.87 | 16.15–16.29 | 63 / 65 °C | 5/5 |

## Conditions and limitations

Both series use the same software versions, workflow, model files (verified through their sizes, metadata and sampled checksums), and seed sequence. Each model runs in a separate ComfyUI process with Dynamic VRAM enabled. The driver manages clock frequencies automatically. The system was rebooted between series, so disk cache state and initial temperatures could differ.

Legacy RM was active for the first image-generation benchmark, and GSP RM was active for the second. The GEMM control tests also include a measurement taken after enabling GSP and before the unlock. A complete control run of all models with GSP and without the unlock is unavailable, so the changes in generation time may include the influence of the driver mode.

The second USB boot log records successful completion of the Turing transaction. Windows detects the GPU without errors. The comparison confirms a change in FP16 GEMM throughput.

We checked RGB pixel equality for matching seeds. We did not perform a separate image-quality assessment.

After 15 image generations, another GEMM measurement yielded 39.06 TFLOPS for 4096² and 38.11 TFLOPS for 8192². Performance remained elevated.

## Measurement data

- [Pre-unlock report](krea2-pre-unlock-20261220-report.md)
- [Pre-unlock measurements](pre-unlock.json)
- [Post-unlock measurements](post-unlock.json)
- [Paired generation and GEMM control measurements](driver-pairs.json)
