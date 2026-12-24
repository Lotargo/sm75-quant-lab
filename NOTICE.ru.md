# Авторы и зависимости

[English](NOTICE.md) · **Русский** · [Главная](README.ru.md)

В SM75 Quant Lab мы разработали инструменты прямой конвертации исходных чекпойнтов, проверки реконструкции и данных весов, а также дополнительные CUDA-ядра. Конвертер использует примитивы ConvRot из comfy-kitchen. CUDA-ядра используют шаблоны Memory Efficient Attention из PyTorch и NVIDIA CUTLASS. Для воспроизведения сборки используйте указанные версии внешних зависимостей. В репозитории нет копий сторонних шаблонов и весов моделей.

- [PyTorch](https://github.com/pytorch/pytorch/tree/cf30153c4c131c8164ee7798e5022d810682e2cb) (BSD-3-Clause)
- [NVIDIA CUTLASS](https://github.com/NVIDIA/cutlass/tree/da5e086dab31d63815acafdac9a9c5893b1c69e2) (BSD-3-Clause)
- [ComfyUI](https://github.com/Comfy-Org/ComfyUI) обеспечивает штатную загрузку моделей, кэширование, подкачку весов и исполнение графов. [comfy-kitchen](https://github.com/Comfy-Org/comfy-kitchen) предоставляет примитивы ConvRot и нативные операторы для конвертации и вычислений.
- [ComfyUI Turing Utils](https://github.com/wjie98/comfyui-turing-utils/blob/0b5218fb38ea533bff02658c267ca69273e0cec2/README.md) представляет независимую реализацию, которую мы оценили в [сравнении на фиксированных весах](https://github.com/Lotargo/ComfyUI-Krea2-SM75/blob/main/benchmarks/comparison.md).
- [ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF) (City96, Apache-2.0). Из этого проекта мы использовали конвертер Q8_CR и правила размещения данных ConvRot. Для экспериментов с этим форматом мы написали собственную утилиту перепаковки.
- Krea 2, Moody Krea 2 Mix, BackTo2K, WAN 2.2, Juggernaut XL, Qwen3-VL и все упомянутые в отчётах LoRA принадлежат их авторам. Получайте модели на условиях соответствующих лицензий. В репозитории нет сторонних весов, извлечённых из моделей тензоров и готовых чекпойнтов.

[Лицензия репозитория](LICENSE) распространяется на наши инструменты и исходные тексты. Внешние зависимости сохраняют свои лицензии.
