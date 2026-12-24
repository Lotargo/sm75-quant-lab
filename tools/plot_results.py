"""Rebuild the English and Russian figures from the public JSON measurements."""

import json
import math
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[1]
BLUE, TEAL, GRAY = "#334E68", "#007F79", "#58677E"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelcolor": "#243746",
        "text.color": "#243746",
        "xtick.color": "#243746",
        "ytick.color": "#243746",
        "axes.edgecolor": "#B4C0CA",
        "figure.facecolor": "white",
        "svg.hashsalt": "sm75-quant-lab",
    }
)


def load(name):
    return json.loads((ROOT / "evidence" / (name + ".json")).read_bytes())


def render(language):
    ru = language == "ru"
    out = ROOT / "charts" / ("ru" if ru else "")
    out.mkdir(exist_ok=True, parents=True)

    def tr(en, russian):
        return russian if ru else en

    def decimal(s):
        return s.replace(".", ",") if ru else s

    def labels(ax, bars, precision=2, suffix=""):
        ax.bar_label(
            bars,
            labels=[decimal(f"{v:.{precision}f}") + suffix for v in bars.datavalues],
            padding=4,
            fontsize=9,
        )

    def finish(fig, name, title, note):
        fig.suptitle(title, fontweight="bold", fontsize=14, y=0.955)
        fig.text(
            0.5,
            0.045,
            note,
            fontsize=9.5,
            color=GRAY,
            ha="center",
            va="bottom",
            linespacing=1.5,
        )
        footer_margin = 0.13 + 0.045 * max(0, note.count("\n") - 1)
        fig.tight_layout(rect=(0.015, footer_margin, 0.99, 0.905), pad=1.4)
        fig.savefig(out / (name + ".png"), dpi=170, facecolor="white")
        svg = out / (name + ".svg")
        fig.savefig(svg, facecolor="white", metadata={"Date": None})
        svg.write_text(
            "\n".join(
                line.rstrip() for line in svg.read_text(encoding="utf-8").splitlines()
            )
            + "\n",
            encoding="utf-8",
        )
        plt.close(fig)

    seconds = tr("Seconds", "Секунды")

    def axes_style(ax, peak, unit, horizontal=False):
        if horizontal:
            ax.invert_yaxis()
            ax.set_xlabel(unit)
            ax.set_xlim(0, peak * 1.17)
        else:
            ax.set_ylabel(unit)
            ax.set_ylim(0, peak * 1.19)
        axis = ax.xaxis if horizontal else ax.yaxis
        axis.set_major_formatter(FuncFormatter(lambda n, _: decimal(f"{n:g}")))
        axis.grid(alpha=0.16)
        ax.set_axisbelow(True)

    def pairs(ax, names, before, after, unit=seconds, horizontal=False):
        x = np.arange(len(names))
        if horizontal:
            ax.set_yticks(x, names)
        else:
            ax.set_xticks(x, names)
        bars = ax.barh if horizontal else ax.bar
        handles = []
        for vals, color, shift in [(before, BLUE, -0.19), (after, TEAL, 0.19)]:
            group = bars(x + shift, vals, 0.35, color=color)
            handles.append(group)
            labels(ax, group)
        axes_style(ax, max(*before, *after), unit, horizontal)
        return handles

    def legend(ax, handles, names, ncol=2):
        ax.legend(
            handles,
            names,
            loc="lower center",
            bbox_to_anchor=(0.5, 1.01),
            ncol=ncol,
            frameon=False,
            fontsize=10,
        )

    keys = ["FP16", "INT8", "W4A4"]
    pre = load("pre-unlock")
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    h = pairs(
        ax,
        ["FP16*", tr("Our INT8 ConvRot", "Наш INT8 ConvRot"), tr("Our W4A4 ConvRot", "Наш W4A4 ConvRot")],
        [pre[k]["cold_s"] for k in keys],
        [pre[k]["median_s"] for k in keys],
    )
    legend(
        ax,
        h,
        tr(
            ("First generation", "Median of 4 warm runs"),
            ("Первый запуск", "Медиана 4 прогретых запусков"),
        ),
    )
    finish(
        fig,
        "cold-warm",
        tr(
            "Krea 2 Turbo v4 | First and warm runs",
            "Krea 2 Turbo v4 | Первый запуск и повторные генерации",
        ),
        tr(
            "896 × 1152, 8 steps, CFG 1, same seeds, before the driver experiment.\nThe file labelled FP16* includes 0.665 GB of FP8 tensors.",
            "896 × 1152, 8 шагов, CFG 1, одинаковые сиды, до эксперимента с драйвером.\nВ файле FP16* содержится 0,665 ГБ тензоров FP8.",
        ),
    )

    # The VAE comparison and the two UNet sweeps are independent series.
    # Seed 26000 is the cold job, excluded from both VAE medians.
    warm_seeds = [26001, 26002, 26003, 26004]
    vae = [r for r in load("sdxl-vae")["pairs"] if r["seed"] != 26000]
    if sorted(r["seed"] for r in vae) != warm_seeds:
        raise ValueError("Unexpected seeds in the SDXL VAE comparison")
    vae_times = [median(r[key] for r in vae) for key in ("fp32_total", "fp16_total")]

    def unet_times(name, seeds):
        runs = load(name)["runs"]
        times = []
        for mode in keys:
            rows = [r for r in runs if r["mode"] == mode]
            if sorted(r["seed"] for r in rows) != seeds or any(
                r["unet_calls"] != 18 for r in rows
            ):
                raise ValueError(f"Unmatched SDXL trials in {name} for {mode}")
            times.append(median(r["job_seconds"] for r in rows))
        return times

    small = unet_times("sdxl-unet-1mp", warm_seeds)
    large = unet_times("sdxl-unet-3mp", [26011])

    fig, axes = plt.subplots(1, 3, figsize=(12, 5.7))
    # Use the same time scale for both 1024 px comparisons.
    small_peak = max(vae_times + small)
    panels = [
        ("1024 × 1024 · VAE", ["FP32", "FP16"], vae_times, small_peak),
        ("1024 × 1024 · UNet", keys, small, small_peak),
        ("1536 × 1952 · UNet", keys, large, max(large)),
    ]
    for ax, (title, names, times, peak) in zip(axes, panels, strict=True):
        best = min(times)
        if best == times[0]:
            summary = tr(f"{names[0]} was fastest", f"Быстрее всего {names[0]}")
        else:
            pct = decimal(f"{100 * (1 - best / times[0]):.1f}")
            summary = tr(f"{pct}% less time", f"На {pct}% меньше времени")
        colors = [TEAL if t == best else BLUE for t in times]
        bars = ax.bar(names, times, width=0.62, color=colors)
        labels(ax, bars, precision=2)
        axes_style(ax, peak, seconds)
        ax.tick_params(axis="both", labelsize=10)
        ax.set_title(title, fontsize=11, weight="bold", pad=28)
        ax.text(
            0.5,
            1.035,
            summary,
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            color=TEAL,
            weight="bold",
            fontsize=10,
        )
    finish(
        fig,
        "sdxl-juggernaut",
        tr(
            "SDXL | Juggernaut XL Ragnarok in 18 steps",
            "SDXL | Juggernaut XL Ragnarok за 18 шагов",
        ),
        tr(
            "Full job time. The VAE test used the FP16 checkpoint. Both UNet tests used the FP16 VAE.\n1024 × 1024 shows medians of four warm runs. At 1536 × 1952 we used one matched seed per format.",
            "Полное время генерации. В тесте VAE использовали чекпойнт FP16, в обоих тестах UNet оставили VAE в FP16.\nНа 1024 × 1024 показаны медианы четырёх прогретых запусков, на 1536 × 1952 проверили один общий сид.",
        ),
    )

    driver = load("driver-pairs")
    fig, axes = plt.subplots(
        1, 2, figsize=(11, 5.7), gridspec_kw={"width_ratios": [1, 1.3]}
    )
    for ax, title in zip(
        axes,
        tr(
            ("FP16 GEMM throughput", "Warm generation time"),
            ("Производительность FP16 GEMM", "Время после прогрева"),
        ),
        strict=True,
    ):
        ax.set_title(title, fontsize=11, pad=39, weight="bold")
    h = pairs(
        axes[0],
        [f"{v['matrix']}²" for v in driver["gemm"]],
        [v["gsp_pre"] for v in driver["gemm"]],
        [v["gsp_post"] for v in driver["gemm"]],
        "TFLOPS",
    )
    legend(axes[0], h, tr(("GSP", "GSP + unlock"), ("GSP", "GSP + анлок")))
    h = pairs(
        axes[1],
        ["FP16*", tr("Our INT8", "Наш INT8"), tr("Our W4A4", "Наш W4A4")],
        *[
            [driver["modes"][k][phase]["median_s"] for k in keys]
            for phase in ("before", "after")
        ],
    )
    legend(axes[1], h, tr(("Legacy RM", "GSP + unlock"), ("Legacy RM", "GSP + анлок")))
    finish(
        fig,
        "driver-unlock",
        tr(
            "Driver unlock | FP16 GEMM and Krea 2 Turbo v4",
            "Анлок драйвера | FP16 GEMM и Krea 2 Turbo v4",
        ),
        tr(
            "Only the GEMM test held GSP constant. Full jobs also switched from Legacy RM to GSP.\n896 × 1152, 8 steps, 4 warm runs per format. FP16* includes FP8 tensors. All 15 before/after RGB pairs matched.",
            "Только в тесте GEMM режим GSP оставался постоянным. В генерации также менялся режим драйвера.\n896 × 1152, 8 шагов, 4 прогретых запуска. FP16* содержит и FP8. Совпали все 15 пар RGB до и после анлока.",
        ),
    )

    w, m = load("bf16-weight-errors"), load("bf16-mlp-errors")
    err = [
        100 * math.sqrt(sum(r[k] for r in w) / sum(r["norm"] for r in w))
        for k in ("old", "direct")
    ]
    mlp = [100 * median(r[k] for r in m) for k in ("via_int8", "direct")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.3))
    titles = tr(
        ("All 256 weight matrices", "First MLP, 8 recorded inputs"),
        ("Все 256 матриц весов", "Первый MLP, 8 записанных входов"),
    )
    for ax, vals, title in zip(axes, [err, mlp], titles, strict=True):
        bars = ax.bar([0, 1], vals, color=[BLUE, TEAL], width=0.62)
        ax.set_xticks(
            [0, 1],
            tr(["Via INT8", "Direct from BF16"], ["Через INT8", "Из BF16 напрямую"]),
        )
        labels(ax, bars, 3, "%")
        axes_style(
            ax, max(vals), tr("Relative L2 error (%)", "Относительная ошибка L2 (%)")
        )
        ax.set_title(title, fontsize=11, pad=12)
    finish(
        fig,
        "source-precision",
        tr("Moody v4 | Two routes to W4A4", "Moody v4 | Два способа получить W4A4"),
        tr(
            "Direct conversion reduced reconstruction error in every matrix.\nWe used the original BF16 weights as the reference and computed the MLP reference in FP32.",
            "Прямая конвертация снизила ошибку во всех матрицах.\nЗа эталон мы взяли исходные веса BF16 и вычислили выход MLP в FP32.",
        ),
    )

    gguf = load("gguf-benchmark")["variants"]
    fig, ax = plt.subplots(figsize=(9.5, 5.1))
    vals = [gguf[k]["median_job_seconds"] for k in ("FP16", "Q8_0", "Q2_K", "Q8_CR")]
    bars = ax.barh(np.arange(4), vals, color=[BLUE, BLUE, BLUE, TEAL])
    ax.set_yticks(
        np.arange(4), ["FP16* safetensors", "Q8_0 GGUF", "Q2_K GGUF", "Q8_CR GGUF"]
    )
    labels(ax, bars, suffix=tr(" s", " с"))
    axes_style(
        ax,
        max(vals),
        tr("Warm job time (seconds)", "Полное время после прогрева (с)"),
        True,
    )
    finish(
        fig,
        "early-gguf",
        tr(
            "Krea 2 Turbo v4 | Early GGUF comparison",
            "Krea 2 Turbo v4 | Первые замеры GGUF",
        ),
        tr(
            "Two warm runs per format at 896 × 1152, 8 steps. FP16* includes 0.665 GB of FP8 tensors.\nQ8_CR uses native INT8. The Q4_CR_L series stopped during warm-up.",
            "По два прогретых запуска на формат, 896 × 1152, 8 шагов. FP16* содержит 0,665 ГБ FP8.\nQ8_CR использует нативный INT8. Серию Q4_CR_L остановили на прогреве.",
        ),
    )

    a = load("krea-attention")
    sizes = ["1MP", "2MP", "3MP"]
    attention = tr(
        ("Stock attention", "SM75 attention"), ("Штатное внимание", "Внимание для SM75")
    )
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    h = pairs(
        ax,
        ["896 × 1152", "1248 × 1600", "1536 × 1952"],
        [a["BASE"]["medians"][k]["job_s"] for k in sizes],
        [a["EXACT"]["medians"][k]["job_s"] for k in sizes],
    )
    legend(ax, h, attention)
    finish(
        fig,
        "krea-attention",
        tr(
            "Our Turbo v4 W4A4 | Additional CUDA attention",
            "Наш Turbo v4 W4A4 | Дополнительное CUDA-внимание",
        ),
        tr(
            "Same converted W4A4 and earlier normalization/residual kernels in both modes.\nFull job time, 8 steps. All paired RGB and DiT hashes matched.\n1 MP: three warm pairs. 2 and 3 MP: one pair each.",
            "Одинаковые веса W4A4 и прежние ядра нормализации и остаточных связей в обоих режимах.\nПолное время, 8 шагов. Все парные хеши RGB и DiT совпали.\n1 МП: три прогретые пары. 2 и 3 МП: по одной паре.",
        ),
    )

    a = load("moody-attention")["acceptance"]["results"]
    names = [
        tr("W4A4 first run", "W4A4 первый запуск"),
        tr("W4A4 warm", "W4A4 после прогрева"),
        "W4A4 + 2 LoRA (A)",
        "W4A4 + 2 LoRA (B)",
        "W4A4 Edit",
        "INT8",
        "INT8 + 2 LoRA",
        "BackTo2K INT8 Edit",
    ]
    fig, ax = plt.subplots(figsize=(10.5, 7))
    h = pairs(
        ax,
        names,
        [v["base"]["job_s"] for v in a.values()],
        [v["optimized"]["job_s"] for v in a.values()],
        horizontal=True,
    )
    legend(ax, h, attention)
    finish(
        fig,
        "moody-edit-lora",
        tr(
            "Moody v4 and BackTo2K | Attention with LoRA and Edit",
            "Moody v4 и BackTo2K | Внимание с LoRA и в режиме Edit",
        ),
        tr(
            "Each row fixes our converted weights and seed. Earlier normalization/residual kernels are disabled in both modes.\nA and B use the same LoRA stack with different seeds. First run includes the equivalence check.\nAll 8 image pairs and 64 DiT hashes matched.",
            "В каждой паре фиксированы наши сконвертированные веса и сид. Прежние CUDA-ядра блоков выключены в обоих режимах.\nВ A и B разные сиды при тех же LoRA. Первый запуск включает проверку точности.\nСовпали все 8 пар изображений и 64 хеша DiT.",
        ),
    )

    w = load("wan-attention")["cases"]
    fig, axes = plt.subplots(
        1, 2, figsize=(10, 5.5), gridspec_kw={"width_ratios": [1.25, 1]}
    )
    for ax, cases, names in zip(
        axes,
        [["FP8", "INT8"], ["A14B"]],
        [["5B FP8", "5B INT8"], ["A14B Q4_K_S"]],
        strict=True,
    ):
        h = pairs(
            ax,
            names,
            [w[k]["timings"]["base"]["self_s"] for k in cases],
            [w[k]["timings"]["fast"]["self_s"] for k in cases],
        )
        legend(ax, h, tr(("PyTorch attention", "SM75 attention"), ("Внимание PyTorch", "Внимание SM75")))
    finish(
        fig,
        "wan-attention",
        tr("WAN 2.2 | Self-attention time", "WAN 2.2 | Время самовнимания"),
        tr(
            "One matched local video pair per model, 4 denoising steps. 97 frames per 5B video, 65 for A14B.\nAll 259 frames matched before encoding and after RGB decoding.",
            "Одна локальная пара роликов на модель, 4 шага. По 97 кадров в 5B и 65 в A14B.\nВсе 259 кадров совпали до кодирования и после декодирования в RGB.",
        ),
    )

    x = load("weight-residency")
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.3))
    for ax, key, unit in [
        (axes[0], "weight_GB", tr("Measured DiT weight uploads (GB)", "Измеренные загрузки весов DiT (ГБ)")),
        (axes[1], "job_s", tr("Full job time (seconds)", "Полное время (с)")),
    ]:
        before = [x["BASE"]["medians"][k][key] for k in sizes]
        after = [x["CACHE_UP_REFILL"]["medians"][k][key] for k in sizes]
        after[-1] = x["NATIVE_CACHE_UP_REFILL"]["medians"]["3MP"][key]
        h = pairs(
            ax, [f"{i} " + tr("MP", "МП") for i in [1, 2, 3]], before, after, unit
        )
        legend(ax, h, tr(("W4A4 control", "W4A4 + cache"), ("Контроль W4A4", "W4A4 + кэш")))
    finish(
        fig,
        "residency",
        tr(
            "Weight caching | Transfers and full job time",
            "Кэш весов | Объём передачи и полное время генерации",
        ),
        tr(
            "Both series use our converted W4A4 and earlier validated CUDA kernels.\nMeasured explicit DiT weight uploads. At 1 and 2 MP we used two streams. At 3 MP the candidate also uses the native allocator.\nThe cache reduced the measured uploads while full-job time changed little.",
            "Обе серии используют наш W4A4 и прежние проверенные CUDA-ядра.\nИзмерены явные загрузки весов DiT. На 1 и 2 МП два потока. На 3 МП также изменён аллокатор на native.\nКэш сократил измеренный объём загрузок. Полное время почти не изменилось.",
        ),
    )


if __name__ == "__main__":
    for lang in ("en", "ru"):
        render(lang)
