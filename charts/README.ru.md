# Графики замеров

[English](README.md) · **Русский** · [Главная](../README.ru.md) · [Полный отчёт](../docs/history.ru.md)

Все 13 графиков на двух языках построены по одним и тем же [замерам](../evidence/README.ru.md). Из корня репозитория запустите `python tools/plot_results.py` для локальных графиков и `python tools/plot_cloud.py` для четырёх облачных.

## Первые замеры GGUF

[PNG](ru/early-gguf.png) · [SVG](ru/early-gguf.svg)

![Первые замеры GGUF](ru/early-gguf.png)

## Первое изображение и повторные запуски

[PNG](ru/cold-warm.png) · [SVG](ru/cold-warm.svg)

![Первое изображение и повторные запуски](ru/cold-warm.png)

## SDXL · Juggernaut XL Ragnarok, 18 шагов

[PNG](ru/sdxl-juggernaut.png) · [SVG](ru/sdxl-juggernaut.svg)

![SDXL · Juggernaut XL Ragnarok, 18 шагов](ru/sdxl-juggernaut.png)

## Анлок драйвера, FP16 GEMM и Krea 2

[PNG](ru/driver-unlock.png) · [SVG](ru/driver-unlock.svg)

![Анлок драйвера, FP16 GEMM и Krea 2](ru/driver-unlock.png)

## Точность исходника Moody v4

[PNG](ru/source-precision.png) · [SVG](ru/source-precision.svg)

![Точность исходника Moody v4](ru/source-precision.png)

## Перенос весов и время генерации

[PNG](ru/residency.png) · [SVG](ru/residency.svg)

![Перенос весов и время генерации](ru/residency.png)

## Внимание Krea 2 на 1–3 МП

[PNG](ru/krea-attention.png) · [SVG](ru/krea-attention.svg)

![Внимание Krea 2 на 1–3 МП](ru/krea-attention.png)

## Moody v4, LoRA и Edit

[PNG](ru/moody-edit-lora.png) · [SVG](ru/moody-edit-lora.svg)

![Moody v4, LoRA и Edit](ru/moody-edit-lora.png)

## Самовнимание WAN 2.2

[PNG](ru/wan-attention.png) · [SVG](ru/wan-attention.svg)

![Самовнимание WAN 2.2](ru/wan-attention.png)

## Облако · Первый и прогретый запуск Krea 2 для разных форматов весов

[PNG](ru/cloud-krea2-formats.png) · [SVG](ru/cloud-krea2-formats.svg)

![Форматы весов Krea 2 на Colab и Kaggle](ru/cloud-krea2-formats.png)

## Облако · Дополнительное ускорение CUDA-ядрами на T4

[PNG](ru/cloud-krea2-kernels.png) · [SVG](ru/cloud-krea2-kernels.svg)

![Парные сравнения CUDA-ядер Krea 2 на T4](ru/cloud-krea2-kernels.png)

## Наш сконвертированный Turbo v4 W4A4 на RTX 2070 Super, T4 и L4

[PNG](ru/cloud-turbo-v4-hardware.png) · [SVG](ru/cloud-turbo-v4-hardware.svg)

![Сравнение оборудования на нашем W4A4 Turbo v4 при 1–3 МП](ru/cloud-turbo-v4-hardware.png)

## Облако · Генерация видео WAN 2.2 на T4

[PNG](ru/cloud-wan-kernels.png) · [SVG](ru/cloud-wan-kernels.svg)

![Прогретые замеры WAN 2.2 и проверка совпадения результатов](ru/cloud-wan-kernels.png)
