# Benchmark charts

**English** · [Русский](README.ru.md) · [Home](../README.md) · [Full history](../docs/history.md)

All 13 charts use the same [measurements](../evidence/README.md) in both languages. From the repository root run `python tools/plot_results.py` for the local charts and `python tools/plot_cloud.py` for the four cloud charts.

## Early GGUF comparison

[PNG](early-gguf.png) · [SVG](early-gguf.svg)

![Early GGUF comparison](early-gguf.png)

## First image and warm runs

[PNG](cold-warm.png) · [SVG](cold-warm.svg)

![First image and warm runs](cold-warm.png)

## SDXL · Juggernaut XL Ragnarok, 18 steps

[PNG](sdxl-juggernaut.png) · [SVG](sdxl-juggernaut.svg)

![SDXL · Juggernaut XL Ragnarok, 18 steps](sdxl-juggernaut.png)

## Driver unlock, FP16 GEMM and Krea 2

[PNG](driver-unlock.png) · [SVG](driver-unlock.svg)

![Driver unlock, FP16 GEMM and Krea 2](driver-unlock.png)

## Moody v4 source precision

[PNG](source-precision.png) · [SVG](source-precision.svg)

![Moody v4 source precision](source-precision.png)

## Weight transfers and job time

[PNG](residency.png) · [SVG](residency.svg)

![Weight transfers and job time](residency.png)

## Krea 2 attention at 1–3 MP

[PNG](krea-attention.png) · [SVG](krea-attention.svg)

![Krea 2 attention at 1–3 MP](krea-attention.png)

## Moody v4, LoRA and Edit

[PNG](moody-edit-lora.png) · [SVG](moody-edit-lora.svg)

![Moody v4, LoRA and Edit](moody-edit-lora.png)

## WAN 2.2 self-attention

[PNG](wan-attention.png) · [SVG](wan-attention.svg)

![WAN 2.2 self-attention](wan-attention.png)

## Cloud · Krea 2 first and warm jobs by weight format

[PNG](cloud-krea2-formats.png) · [SVG](cloud-krea2-formats.svg)

![Krea 2 weight formats on Colab and Kaggle](cloud-krea2-formats.png)

## Cloud · Additional CUDA kernel improvements on T4

[PNG](cloud-krea2-kernels.png) · [SVG](cloud-krea2-kernels.svg)

![Matched Krea 2 kernel comparisons on T4](cloud-krea2-kernels.png)

## Our converted Turbo v4 W4A4 on RTX 2070 Super, T4 and L4

[PNG](cloud-turbo-v4-hardware.png) · [SVG](cloud-turbo-v4-hardware.svg)

![Our converted Turbo v4 W4A4 hardware comparison, 1–3 MP](cloud-turbo-v4-hardware.png)

## Cloud · WAN 2.2 video generation on T4

[PNG](cloud-wan-kernels.png) · [SVG](cloud-wan-kernels.svg)

![WAN 2.2 warm video generation and equality checks](cloud-wan-kernels.png)
