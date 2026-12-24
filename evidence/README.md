# Experiment reports and measurements

**English** · [Русский](README.ru.md) · [Home](../README.md) · [Full history](../docs/history.md)

These 16 public reports cover the local 8 GiB RTX 2070 Super Mobile experiments and the subsequent Tesla T4 and NVIDIA L4 cloud validation. Each report links to the corresponding translation. Numerical data are shared between the two editions. [View charts](../charts/README.md)

## Driver, precision and formats

- [Krea 2, SDXL, VAE and video results](2026-12-20-rtx2070-super-comfy-summary.md)
- [Krea 2 Turbo v4 before the driver change](krea2-pre-unlock-20261220-report.md)
- [Driver unlock, GSP and paired image runs](krea2-post-unlock-20261220-paired-report.md)
- [WAN 2.2 5B before and after the unlock](wan22-post-unlock-20261220-comparison.md)
- [W4A8 with INT8 matrix multiplication](krea2-w4a8-20261220-report.md)
- [W4A16 with FP16 matrix multiplication](krea2-w4a16-20261220-report.md)
- [W4A4 fusion and a rejected rotation kernel](krea2-w4a4-fused-20261220-report.md)
- [Quantizing Juggernaut XL at 1 and 3 MP](juggernaut-xl-quant-20261220-report.md)

## CUDA kernels, memory and attention

- [Our CUDA normalization and residual kernels](krea2-custom-kernels-20261220-report.md)
- [Buffer reuse and grouped FP16 attention](krea2-resident-arena-sm75-20261220-report.md)
- [Weight residency and CUDA streams](krea2-weight-residency-20261220-report.md)
- [Exact Krea 2 attention at 1–3 MP](krea2-exact-attention-sm75-20261221.md)
- [Moody v4 and BackTo2K with LoRA and Edit](krea2-moody-sm75-20261221.md)
- [Krea 2 / Moody v4 fast SM75 stack: encoder, VAE, LoRA baking, and approximate kernels](krea2-fast-sm75-20261224.md)
- [WAN 2.2 self-attention on 5B and A14B](wan22-attention-sm75-20261221.md)

## Linux and cloud validation

- [Krea 2 and WAN 2.2 on Colab and Kaggle T4, plus Krea 2 on L4](cloud-validation-20261221.md)
- [Full timing and equality data](cloud-validation.json) · [Per-worker API graphs, execution events and hashes](cloud/)
- [Byte-identical laptop pipeline on Kaggle](cloud/local-kaggle-exact-pipeline.json) · [Encoder and checkpoint identities](cloud/kaggle-t4-local-encoder/)
- [WAN raw model and VAE output validation](cloud/kaggle-t4-wan-raw/raw-validation-summary.json) · [Colab diagnostic](cloud/colab-t4-wan-diagnostic/summary.json)
- [Dispatch evidence](cloud/dispatch-summary.json) · [Linux build verification](cloud/linux-portability-verification.json) · [Media hash verification](cloud/artifact-verification.json)

## Numerical data

| Experiment | JSON |
|---|---|
| FP16 and driver settings | [fp16-accumulation](fp16-accumulation.json) · [driver-settings](driver-settings.json) |
| GGUF and validation | [gguf-benchmark](gguf-benchmark.json) · [q8cr-conversion](q8cr-conversion.json) · [q4-verification](q4-verification.json) |
| Native safetensors | [model-conversion](model-conversion.json) · [native-repack](native-repack.json) · [ui-observations](ui-observations.json) |
| Encoder, VAE and TensorRT | [encoder](encoder.json) · [qwen-vae](qwen-vae.json) · [tensorrt-mlp](tensorrt-mlp.json) · [tensorrt-renders](tensorrt-renders.json) |
| Moody v4 source precision | [bf16-weight-errors](bf16-weight-errors.json) · [bf16-mlp-errors](bf16-mlp-errors.json) · [bf16-renders](bf16-renders.json) · [moody-w4a4-via-int8-renders](moody-w4a4-via-int8-renders.json) |
| Turbo source precision | [f32-precision](f32-precision.json) · [f32-renders](f32-renders.json) |
| Driver experiment | [pre-unlock](pre-unlock.json) · [post-unlock](post-unlock.json) · [driver-pairs](driver-pairs.json) |
| SDXL · Juggernaut XL | [sdxl-vae](sdxl-vae.json) · [sdxl-unet-1mp](sdxl-unet-1mp.json) · [sdxl-unet-3mp](sdxl-unet-3mp.json) |
| INT4 and memory | [w4a4-mlp](w4a4-mlp.json) · [w4a4-fusion](w4a4-fusion.json) · [weight-residency](weight-residency.json) |
| Attention | [krea-attention](krea-attention.json) · [moody-attention](moody-attention.json) · [wan-attention](wan-attention.json) |
| Direct weight conversion checks | [backto2k-weight-errors](backto2k-weight-errors.json) · [moody-int8-source-errors](moody-int8-source-errors.json) · [backto2k-converter-verification](backto2k-converter-verification.json) |
| Block kernel checks | [synthetic checks](krea-block-probe.json) · [machine instructions](krea-block-sass.json) |

The [manifest](manifest.json) indexes 288 source artifacts, including the 16 public bilingual report pairs and the structured cloud evidence. Two local galleries have source references and hashes only. `original_sha256` describes the source before filtering, editing and translation. `source_id` is used where an original path is omitted. Model weights, recorded activation tensors, generated media and raw machine logs remain outside this repository. Selected neutral cloud comparison images are available in the [extension repository](https://github.com/Lotargo/ComfyUI-Krea2-SM75/tree/main/benchmarks/images).
