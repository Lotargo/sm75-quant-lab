# Research summary

**English** · [Русский](summary.ru.md) · [Full history](history.md) · [Reproduction guide](reproduce.md) · [All reports](../evidence/README.md)

10–21 December 2026 · GeForce RTX 2070 Super Mobile, 8 GiB VRAM, SM75 · Windows 11 · ComfyUI 0.47.3 · CUDA 13.0 · PyTorch 2.13.0+cu130 · comfy-kitchen 0.2.42

## What worked on Krea 2

We started with a puzzle. A smaller file often took just as long to generate an image. With eight steps at 896 × 1152, Q8_0 and Q2_K took about 45 seconds against 47.55 s for the FP16 file. Native INT8 execution with Q8_CR GGUF brought the warm job down to 25.28 s. Q4_CR_L took over ten minutes during warm-up even though every packed byte matched the CPU reconstruction. Its slowdown remains unexplained.

We repacked four Q8_CR models into native safetensors. The INT8 payloads stayed identical. In everyday use, we saw recurring preparation delays with GGUF and more consistent model reuse with the native loader. The interactive runs varied in step count and cache state. They cannot establish a container-only speedup.

In the matched Turbo v4 series before changing the driver, our native INT8 and W4A4 ConvRot checkpoints reduced the warm median from 43.670 s on the FP16-labelled source to 24.005 and 16.657 s respectively. The file sizes were 24.98, 13.79 and 7.54 GB, and the W4A4 first job took 24.136 s against 61.229 s for the source. Our INT8 file used the Q8_CR conversion and lossless repacking route, and W4A4 was converted from F32. W4A8 and W4A16 used the same packed four-bit weights and took 24.575 and 31.00 s respectively in later tests. INT8 came closer to the FP16 reference than any of the four-bit variants in the measured MLP.

## What the driver experiment added

Holding GSP constant, the UEFI unlock raised standard FP16 GEMM throughput by 37.4% at 4096² and 40.6% at 8192². The full generation tests also switched driver mode from Legacy RM to GSP. Warm times went from 43.67 to 33.10 s for FP16, 24.00 to 23.71 s for INT8 ConvRot and 16.66 to 16.21 s for W4A4 ConvRot. All 15 same-format before/after image pairs matched. **Both quantized formats were faster before the unlock than FP16 was afterwards.** [Detailed controls](../evidence/krea2-post-unlock-20261220-paired-report.md)

## Precision and image quality

On Moody v4 we compared two routes to W4A4. Quantizing directly from BF16 reduced reconstruction error in every one of 256 matrices compared with going through INT8. Relative L2 error fell from 17.088% to 16.541%. Median error on eight real MLP inputs fell from 4.913% to 4.683%. Warm jobs took 17.346 and 17.336 s respectively for the earlier and direct paths.

In our side-by-side review we could see some loss of detail at W4A4, yet we preferred our direct conversion to the older distributed INT8 images. The error figures compare only the two W4A4 routes. For Turbo, every one of the 12,155,092,992 FP32 values in the F32 source was exactly representable in FP16. All 664,980,044 FP8 values also matched. Check the actual precision of the source.

## Keeping the same pixels

Our earlier CUDA work reduced kernel launches. A separate experimental compact arena reduced peak active PyTorch tensor memory by about 6.2%, with similar whole-GPU VRAM usage and without an established end-to-end speed improvement. At 1 MP, another experiment eliminated 68% of measured DiT weight-upload traffic and saved just 0.069 s against the control with our earlier CUDA kernels already enabled. Much of the transfer already overlapped computation. We rejected a faster rotation kernel because it changed all five image pairs.

Krea 2 shares 12 K/V heads across 48 query heads. We indexed the shared heads directly, chose 128 × 128 tiles and preserved FP16 rounding while fusing normalization, RoPE and gating. On our Turbo v4 W4A4 weights with earlier normalization and residual kernels enabled in both processes, the additional attention specialization reduced full-job time by 8.4–11.9% across 1–3 MP. We matched six RGB pairs and 48 DiT hashes. The Moody and BackTo2K tests added eight matching pairs and 64 DiT hashes, including two LoRAs and Edit reference bias. The first Moody run took longer with the extension.

Direct Moody INT8 conversion from BF16 reduced sampled reconstruction error from 3.7475% to 0.8998% across all 256 matrices. Guarded FP16 block normalization, modulation and residual kernels were subsequently integrated into the automatic extension alongside grouped attention. [Moody INT8 data](../evidence/moody-int8-source-errors.json) · [Block operation checks](../evidence/krea-block-probe.json)

## Where the bottleneck moved

- The INT8 Qwen3-VL converter changed 252 language matrices and preserved all 315 vision tensors. TensorRT improved a single MLP but slowed full jobs.
- FP16 VAE cut Juggernaut XL time from 17.288 to 10.620 s. Krea already used FP16 VAE. SDXL weight compression helped most at 3 MP, where the model used shared system memory.
- WAN 2.2 A14B self-attention fell from 46.462 to 41.144 s. The second steps of both noise stages together fell from 60.934 to 58.756 s. Encoder reuse affected the whole job. In the 5B INT8 pair, the full job increased from 40.331 to 45.905 s alongside a longer VAE decode. Across three local pairs, all 259 frames matched before and after video encoding, along with 12 DiT hashes and three final latents.

## Reproducibility on T4 and L4

On the local RTX 2070 Super, a later comparison on our fixed W4A4 Moody v4 weights yielded a median of 13.889 s with the full extension, a 15.55% reduction against native execution. All 15 pairs of our extension against native execution across Moody and Turbo matched RGB. [Turing Utils comparison](https://github.com/Lotargo/ComfyUI-Krea2-SM75/blob/main/benchmarks/comparison.md).

On Colab T4, official Krea 2 Turbo went from 56.0415 s with published FP8 scaled to 27.8831 s with our direct W4A4 conversion and native execution, then 21.7015 s with our additional CUDA kernels. The total reduction was 61.28%, with 82% of the measured time savings coming from conversion and native execution. With fixed converted weights, all 44/44 paired T4 image results (Colab and Kaggle, official and local v4, including the exact encoder trial) matched RGB. The exact v4 W4A4 in the native Ada runtime on L4 achieved 9.879, 23.493 and 39.326 s across 1–3 MP. At 1 MP on L4, the official Turbo source in native BF16 achieved 20.374 s, scaled FP8 achieved 16.804 s and our W4A4 conversion achieved 9.805 s using native Ada operators.

In the T4 WAN timing series, the A14B warm job fell from 228.972 to 207.039 s in Colab and from 224.807 to 200.095 s in Kaggle. Four separate raw-tensor pairs matched all 356 float VAE frames, 16 DiT steps and four latents. RGB after H.264 decoding varied. [Cloud report](../evidence/cloud-validation-20261221.md).

The initial measurements cover one workstation and specific workflows. The later Linux runs extend the evidence to T4 and L4. The [full history](history.md) includes the conditions and limits of each experiment.
