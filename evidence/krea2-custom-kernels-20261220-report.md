# Custom CUDA kernels for Krea 2

**English** · [Русский](krea2-custom-kernels-20261220-report.ru.md) · [All reports](README.md)

December 20, 2026 · RTX 2070 Super Mobile, SM75, 8 GiB · GSP and UEFI unlock · ComfyUI 0.47.3, comfy-kitchen 0.2.42, PyTorch 2.13.0+cu130.

## Implementation port

We reused techniques from our earlier CUDA kernels for RMSNorm, elementwise operations and resident execution. The original resident runtime was designed for a language model and its packed GEMM uses SIMT. For Krea 2 we retained the native SM75 Tensor Core GEMM.

Porting the original RMSNorm reduction introduced small numerical deviations from the PyTorch reference. The validated implementation therefore reproduces the `vec_size=4` configuration, 32×4 block, reduction order and FP32 intermediate calculations of PyTorch 2.13.0. We fused normalization with modulation while preserving intermediate FP16 rounding, and also fused the gate and residual operations.

| Microbenchmark | Previous time, ms | New time, ms | Accuracy |
|---|---:|---:|---|
| RMSNorm | 1.756 | 0.445 | Bitwise |
| RMSNorm + modulation | 2.715 | 0.516 | Bitwise |
| Gated residual | 0.829 | 0.456 | Bitwise |

## Full graph at 896 × 1152, 8 steps

| Model | Previous median, s | New median, s | Exact RGB matches |
|---|---:|---:|---:|
| W4A4 | 16.297 | 16.773 | 5/5 |
| INT8 | 23.712 | 23.820 | 5/5 |

The separate full-graph series did not establish a speed advantage, although all ten image pairs were identical. In an additional adjacent profiling run, one warm frame improved from 16.745 to 15.805 s with identical RGB pixels.

## Profile of one warm W4A4 step

| GPU kernel metrics | Standard | Custom CUDA kernels |
|---|---:|---:|
| Kernel launches | 1926 | 1570 |
| Sum of kernel durations, ms | 1902.4 | 1783.5 |
| attention_fmha | 706.2 | 719.8 |
| int4_gemm | 610.5 | 615.0 |
| quantization | 156.9 | 161.3 |
| norm | 83.6 | 65.2 |
| gated_residual | 0.0 | 23.5 |
| other | 345.1 | 198.8 |

Attention and INT4 GEMM account for around 69% of total CUDA kernel time in the standard step. They offer the main opportunities for further speed improvements. Summed kernel time differs from elapsed frame time because operations can overlap.

## RAM–VRAM transfers in the recorded trace

We analyzed the same recorded warm step at 896 × 1152 without running a new generation task. The machine had two 16 GiB DDR4 modules configured at 2933 MT/s. `nvidia-smi` reported a PCIe 3.0 ×16 link.

| Metric | Standard | Custom CUDA kernels |
|---|---:|---:|
| Pinned host-to-device copies | 149 | 149 |
| Host-to-device volume, bytes | 1,663,493,120 | 1,663,493,120 |
| Total host-to-device duration, ms | 145.213 | 141.737 |
| Measured copy bandwidth, GB/s | 11.46 | 11.74 |
| Host-to-device overlap with CUDA kernels, ms | 103.317 | 102.250 |
| Host-to-device intervals without concurrent kernels, ms | 41.896 | 39.487 |
| Device-to-device volume, bytes | 187,735,296 | 187,735,296 |

The volume of copied data remained identical after the kernel port. Approximately 71–72% of explicit host-to-device copy time overlapped with CUDA kernels. Temporal overlap alone does not measure the critical path, and the trace does not establish the absence of additional paging mechanisms. We have yet to analyze separate CUDA traces at 2–3 MP.

The logs record `manual cast: torch.float16`, `convrot_w4a4` in Native ops, and asynchronous offload with two streams. The text encoder already uses INT8 ConvRot. The header of the W4A4 file quantized from F32 lists 256 quantized layers, with no detected keys for low-rank SVD branches. The measured configuration uses pure ConvRot.

## Reproduction

The measurements were made in an isolated test environment using historical laboratory scripts (`build.cmd`, `probe.py`, `run.py` and `profile_run.py`). Those scripts are unpublished. The experimental patch was not installed in the regular ComfyUI environment.
