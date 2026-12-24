# Juggernaut XL Ragnarok · INT8 and W4A4 ConvRot

**English** · [Русский](juggernaut-xl-quant-20261220-report.ru.md) · [All reports](README.md)

December 20, 2026 · RTX 2070 Super Mobile, 8 GiB · ComfyUI 0.47.3, comfy-kitchen 0.2.42, PyTorch 2.13.0+cu130, UEFI unlock, Dynamic VRAM and FP16 VAE.

## What saved time at 18 steps?

We first kept the original FP16 checkpoint and changed only the VAE precision. At 1024 × 1024 the median of four warm jobs went from **17.29 s with FP32 VAE to 10.62 s with FP16 VAE** (38.6% less time). Seed 26000 was the cold run. We timed seeds 26001–26004 after warm-up. The median RGB MAE over all five pairs was 0.126/255.

The UNet comparisons below kept the VAE in FP16. At 1024 × 1024 the unquantized UNet had the lowest median. At 1536 × 1952 the single matched seed favored W4A4.

![Full generation time for the VAE and UNet tests](../charts/sdxl-juggernaut.png)

[Paired VAE data](sdxl-vae.json) · [1 MP trials](sdxl-unet-1mp.json) · [3 MP trials](sdxl-unet-3mp.json)

## Quantization

We created two native mixed-precision models from the original full checkpoint `juggernautXL_ragnarok.safetensors`. We quantized 689 linear weight matrices in the UNet transformer blocks, amounting to 4.323 GB of original FP16 weights. Hadamard group size 256 was used for 619 matrices and group size 64 for the 70 matrices with smaller input dimensions. We preserved the raw bytes of the encoder, VAE, convolutional and remaining layers, including the `transformer_blocks.0.attn2.to_k.weight` matrices required by the standard SDXL dimension detection. Both models loaded through `CheckpointLoaderSimple` with native Tensor Core operations. We confirmed `manual cast: torch.float16` and correct SDXL detection.

| Format | Checkpoint, GB | UNet, GB | UNet size reduction |
|---|---:|---:|---:|
| FP16 | 7.105 | 5.135 | |
| INT8 ConvRot | 4.950 | 2.979 | 42.0% |
| W4A4 ConvRot | 3.869 | 1.898 | 63.0% |

Quantizing both variants in a shared streaming pass took 33.3 s (54.4 s in total, including header validation, payload hashing and safetensors integrity checks). We retained the original checkpoint.

## Generation at 1024 × 1024

We used the same graph as in the previous FP16 VAE test, with DPM++ 2M / Karras, CFG 5, 18 steps, batch 1 and identical seeds 26000–26004. We generated one cold and four warm images, plus a separate image for profiling. The five repeated FP16 images all matched the previously saved FP16 reference bit for bit in decoded RGB.

| Format | First image, s | Median warm image, s | KSampler, s | Peak GPU VRAM during UNet, MiB | Whole-job peak, MiB |
|---|---:|---:|---:|---:|---:|
| FP16 | 13.869 | 10.406 | 9.615 | 6676 | 7060 |
| INT8 ConvRot | 15.709 | 11.250 | 10.503 | 5236 | 7284 |
| W4A4 ConvRot | 14.167 | 10.617 | 9.864 | 5044 | 7348 |

During UNet execution, INT8 freed 1440 MiB and W4A4 freed 1632 MiB of observed occupied VRAM across the GPU. The whole-job peak can include VAE decoding and caching of other models under Dynamic VRAM. At this resolution, both quantized models were slightly slower on the complete graph. The trace of a warm step showed no explicit HtoD copies in any mode.

| Format | CUDA kernel launches per step | Cumulative CUDA kernel duration, ms |
|---|---:|---:|
| FP16 | 1995 | 490.32 |
| INT8 | 3358 | 446.32 |
| W4A4 | 2949 | 363.35 |

W4A4 reduced cumulative CUDA kernel duration by 25.9%, with more kernel launches, including activation preparation. This sum differs from the complete step duration.

### Image comparison

| Format | Median RGB MAE relative to FP16 | Median PSNR |
|---|---:|---:|
| INT8 | 8.15/255 | 23.32 dB |
| W4A4 | 30.30/255 | 15.17 dB |

Both models generate a detailed scene matching the prompt. Across the four seeds compared visually, INT8 preserves framing geometry, details and composition close to FP16. W4A4 noticeably changes the composition and individual objects at the same seed. The metrics express similarity to the original FP16 reference. They have limited applicability as general measures of image quality.

## Generation at 1536 × 1952, approximately 3 MP

For each format, we performed a 1024 × 1024 warm-up, generated a complete 3 MP image with seed 26011 and separately captured a CUDA trace on the second UNet invocation of the following job. We stopped the profiling request after saving the trace (seed 26012) and excluded it from the performance and quality measurements. All three complete jobs succeeded with identical settings and 18 steps.

| Format | Complete job, s | KSampler, s | Time reduction | Peak occupied VRAM, MiB |
|---|---:|---:|---:|---:|
| FP16 | 196.771 | 186.837 | | 7791 |
| INT8 | 121.873 | 117.996 | 38.06% | 7785 |
| W4A4 | 113.004 | 109.072 | 42.57% | 7746 |

| Format | Peak PyTorch allocated, MiB | Process WDDM dedicated, MiB | Process WDDM shared, MiB | HtoD per profiled UNet invocation, GB |
|---|---:|---:|---:|---:|
| FP16 | 8813 | 7414 | 7668 | 5.134 |
| INT8 | 8817 | 7441 | 5516 | 2.978 |
| W4A4 | 8813 | 7440 | 4517 | 1.897 |

We measured WDDM dedicated/shared directly for the corresponding test process during active generation, with snapshots approximately halfway through KSampler. These figures describe residency at the time of measurement and may differ from the whole-job peak. PyTorch allocated records the allocator's active intermediate tensors and can exceed physical VRAM through WDDM. At 3 MP the UNet receives a batch of 2 with a 244 × 192 latent. The peak actively allocated tensor volume is about 8.61 GiB for every format. Consequently, even the compact variants require some system memory.

Each mode's trace contains 794 explicit host-to-device copies, amounting to nearly the entire UNet. Quantization reduced this volume by 42.0% for INT8 and 63.0% for W4A4. In this regime, the original FP16 is under heavy memory pressure, and reducing the weight size substantially improves performance, by a factor of 1.61 for INT8 and 1.74 for W4A4. Profiling noticeably changes step duration under VRAM pressure, so the speed comparison uses only complete unprofiled jobs. We have one paired large image per variant so far. Repetitions are required to assess the stability of the measurements.

At 3 MP, the INT8 image remains close to the reference composition (RGB MAE 6.30/255, PSNR 25.78 dB), while W4A4 noticeably changes the locomotive and composition (25.97/255, 16.39 dB). The visually inspected pair retains high scene detail.

We placed the completed checkpoint files in the standard `models/checkpoints` directory and validated them with the standard ComfyUI loader. The production installation's launch configuration and the original model were preserved.
