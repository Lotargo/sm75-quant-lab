# Krea 2 Turbo W4A4 · Exact attention on SM75

**English** · [Русский](krea2-exact-attention-sm75-20261221.ru.md) · [All reports](README.md)

December 21, 2026 · RTX 2070 Super Mobile, 8 GiB · ComfyUI 0.47.3 · PyTorch 2.13.0+cu130 · comfy-kitchen 0.2.42 · CUDA Toolkit 13.0

In this series we reduced total generation time by 8.4–11.9%. With fixed seeds, all six image pairs, including the warm-up pair, matched byte for byte in RGB. The SHA-256 hashes of the DiT output tensors matched at all 48 paired steps. We preserved the production ComfyUI installation.

## End-to-end and attention-block timings

| Dimensions | Control, s | SM75, s | Time saved, s | Time reduction | Attention blocks, before / after, s |
|---|---:|---:|---:|---:|---:|
| 896 × 1152 | 15.249 | 13.975 | 1.274 | 8.4% | 9.240 / 8.009 |
| 1248 × 1600 | 39.107 | 35.100 | 4.007 | 10.2% | 27.864 / 24.218 |
| 1536 × 1952 | 72.840 | 64.165 | 8.675 | 11.9% | 55.961 / 47.434 |

The 1 MP results are medians of three warm images with seeds 26011, 26012 and 26013. Individual timings were 15.179 / 15.320 / 15.249 s in the control and 13.844 / 14.009 / 13.975 s in the experiment. We tested one pair each at 2 MP and 3 MP, with seeds 26001 and 26002, respectively. Timing for the warm-up with seed 26000 is excluded. End-to-end timings come from ComfyUI events and include decoding and saving. We measured attention using CUDA events on the current stream around all 28 complete attention blocks in each of the eight steps, including projections and stream waits.

The peak of active PyTorch tensors within DiT was 567.7 / 1079.6 / 1611.2 MiB respectively in both modes. Whole-GPU VRAM usage sampled every 500 ms over each job peaked at 7641 / 7585 / 7428 MiB for the control and 7617 / 7617 / 7553 MiB for the experiment. We found no evidence of a peak VRAM reduction. The 1 MP peaks are medians.

## Validation

The control uses standard PyTorch attention and our earlier CUDA kernels for normalization and residual operations. Both processes used Krea2Turbo18plusv4-W4A4-ConvRot-from-F32, qwen3vl_4b-INT8-ConvRot and qwen_image_vae, 8 steps of Euler / simple, CFG 1, batch 1, Dynamic VRAM, cudaMallocAsync, two offload streams and FP16 VAE. We disabled the weight cache from the previous experiment. The control series ran first, followed by the experimental series. The railway-station prompt and sequence of resolutions and seeds were identical. Temperature and clock frequency varied. Generalizability is limited by the single prompt and the single pairs at the larger resolutions.

The kernel accesses 12 shared K/V heads directly, avoiding replication to 48 heads. We tested 32 × 128, 64 × 128 and 128 × 128 tiles with two V layouts. All 18 synthetic comparisons of the corrected implementation had zero differing FP16 elements in bitwise validation. For the selected 128 × 128 tile with the original V layout, microbenchmark medians were 20.105 / 77.260 / 168.939 ms, compared with 23.891 / 94.547 / 202.507 ms for the baseline with replication. We took 10 measurements in alternating order. We rejected the first build with combined scales because its rounding differed.

We tested three rounding orders for fused RMSNorm and RoPE. For Q and K, only variant 1, which separately rounds the second product before the FMA, matched the reference. We also tested fusing sigmoid with multiplication. On the first real block we compared Q, K, the attention output and the gate. On the profiled sixth step of the warm-up we recorded 28 invocations of the new kernel, 56 normalizations with RoPE and 28 gates. Over the six jobs, the new attention kernel was invoked 1344 times. The PyTorch profiler reported registration of an external callback from another thread. We captured traces with kernel events and made the primary measurements without the profiler.

After rebuilding, the SASS machine instructions of all three libraries matched those used for the measurements. We retested seed 26000, confirming matching RGB and hashes for all eight DiT outputs. We excluded this validation run from the performance comparison.

The run was confined to the experimental process. Other architectures, drivers, models, LoRA, masks, batch generation and editing were outside the scope of these tests.

[Measurements and hashes](krea-attention.json)
