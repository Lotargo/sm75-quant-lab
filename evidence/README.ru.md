# Отчёты и измерения

[English](README.md) · **Русский** · [Главная](../README.ru.md) · [Полный отчёт](../docs/history.ru.md)

Здесь собраны 16 публичных отчётов о локальных экспериментах на мобильной RTX 2070 Super с 8 ГиБ и последующей облачной проверке на Tesla T4 и NVIDIA L4. В каждом отчёте есть ссылка на его перевод. Численные данные общие для двух языков. [Посмотреть графики](../charts/README.ru.md)

## Драйвер, точность и форматы

- [Сводка по Krea 2, SDXL, VAE и видео](2026-12-20-rtx2070-super-comfy-summary.ru.md)
- [Krea 2 Turbo v4 до изменения драйвера](krea2-pre-unlock-20261220-report.ru.md)
- [Анлок драйвера, GSP и парные генерации](krea2-post-unlock-20261220-paired-report.ru.md)
- [WAN 2.2 5B до и после анлока](wan22-post-unlock-20261220-comparison.ru.md)
- [W4A8 с матричными операциями INT8](krea2-w4a8-20261220-report.ru.md)
- [W4A16 с матричными операциями FP16](krea2-w4a16-20261220-report.ru.md)
- [Объединение операций W4A4 и отклонённое ядро вращения](krea2-w4a4-fused-20261220-report.ru.md)
- [Квантование Juggernaut XL на 1 и 3 МП](juggernaut-xl-quant-20261220-report.ru.md)

## CUDA-ядра, память и внимание

- [Собственные CUDA-ядра нормализации и остаточных связей](krea2-custom-kernels-20261220-report.ru.md)
- [Повторное использование буферов и групповое внимание FP16](krea2-resident-arena-sm75-20261220-report.ru.md)
- [Размещение весов и потоки CUDA](krea2-weight-residency-20261220-report.ru.md)
- [Точное вычисление внимания Krea 2 на 1–3 МП](krea2-exact-attention-sm75-20261221.ru.md)
- [Moody v4 и BackTo2K с LoRA и Edit](krea2-moody-sm75-20261221.ru.md)
- [Быстрый стек Krea 2 / Moody v4 на SM75: энкодер, VAE, запекание LoRA и приближённые ядра](krea2-fast-sm75-20261224.ru.md)
- [Самовнимание WAN 2.2 на 5B и A14B](wan22-attention-sm75-20261221.ru.md)

## Linux и облачная проверка

- [Krea 2 и WAN 2.2 на Colab и Kaggle T4, а также Krea 2 на L4](cloud-validation-20261221.ru.md)
- [Полные данные о времени и совпадении результатов](cloud-validation.json) · [API-графы, события выполнения и хеши по исполнителям](cloud/)
- [Побайтно одинаковый пайплайн ноутбука на Kaggle](cloud/local-kaggle-exact-pipeline.json) · [Идентификация энкодера и чекпойнтов](cloud/kaggle-t4-local-encoder/)
- [Проверка выходов модели и VAE WAN](cloud/kaggle-t4-wan-raw/raw-validation-summary.json) · [Диагностика Colab](cloud/colab-t4-wan-diagnostic/summary.json)
- [Данные о вызовах CUDA-ядер](cloud/dispatch-summary.json) · [Проверка сборки Linux](cloud/linux-portability-verification.json) · [Проверка хешей медиа](cloud/artifact-verification.json)

## Численные данные

| Эксперимент | JSON |
|---|---|
| FP16 и настройки драйвера | [fp16-accumulation](fp16-accumulation.json) · [driver-settings](driver-settings.json) |
| GGUF и проверка данных | [gguf-benchmark](gguf-benchmark.json) · [q8cr-conversion](q8cr-conversion.json) · [q4-verification](q4-verification.json) |
| Нативные safetensors | [model-conversion](model-conversion.json) · [native-repack](native-repack.json) · [ui-observations](ui-observations.json) |
| Энкодер, VAE и TensorRT | [encoder](encoder.json) · [qwen-vae](qwen-vae.json) · [tensorrt-mlp](tensorrt-mlp.json) · [tensorrt-renders](tensorrt-renders.json) |
| Точность исходника Moody v4 | [bf16-weight-errors](bf16-weight-errors.json) · [bf16-mlp-errors](bf16-mlp-errors.json) · [bf16-renders](bf16-renders.json) · [moody-w4a4-via-int8-renders](moody-w4a4-via-int8-renders.json) |
| Точность исходника Turbo | [f32-precision](f32-precision.json) · [f32-renders](f32-renders.json) |
| Эксперимент с драйвером | [pre-unlock](pre-unlock.json) · [post-unlock](post-unlock.json) · [driver-pairs](driver-pairs.json) |
| SDXL · Juggernaut XL | [sdxl-vae](sdxl-vae.json) · [sdxl-unet-1mp](sdxl-unet-1mp.json) · [sdxl-unet-3mp](sdxl-unet-3mp.json) |
| INT4 и память | [w4a4-mlp](w4a4-mlp.json) · [w4a4-fusion](w4a4-fusion.json) · [weight-residency](weight-residency.json) |
| Внимание | [krea-attention](krea-attention.json) · [moody-attention](moody-attention.json) · [wan-attention](wan-attention.json) |
| Проверка прямой конвертации весов | [backto2k-weight-errors](backto2k-weight-errors.json) · [moody-int8-source-errors](moody-int8-source-errors.json) · [backto2k-converter-verification](backto2k-converter-verification.json) |
| Проверка ядер блоков | [синтетические проверки](krea-block-probe.json) · [машинные инструкции](krea-block-sass.json) |

[Манифест](manifest.json) содержит 288 записей об исходных материалах, включая 16 пар публичных отчётов и структурированные облачные данные. Для двух локальных галерей сохранены сведения об источнике и хеши. Поле `original_sha256` относится к оригиналу до фильтрации, редактуры и перевода. Поле `source_id` используется в записях без исходного пути. Веса моделей, записанные тензоры активаций, сгенерированные медиа и необработанные системные журналы хранятся вне этого репозитория. Выбранные нейтральные изображения облачных сравнений доступны в [репозитории расширения](https://github.com/Lotargo/ComfyUI-Krea2-SM75/tree/main/benchmarks/images).
