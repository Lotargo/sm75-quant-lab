"""Build bilingual cloud validation charts from the published measurements."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch


ROOT = Path(__file__).resolve().parents[1]
INK = "#203344"
STOCK = "#304e68"
FAST = "#078a84"
COLD = "#91a4b5"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "axes.titlesize": 13,
    "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK,
    "ytick.color": INK, "svg.fonttype": "none", "svg.hashsalt": "sm75-quant-lab-cloud",
})


def label(en, ru, russian):
    return ru if russian else en


def provider_label(name, russian):
    suffixes = {
        "official Krea 2": ("official Krea 2", "официальный Krea 2"),
        "official Krea 2 recheck": ("official Krea 2, repeated series", "официальный Krea 2, повторная серия"),
        "exact Turbo": ("exact Turbo v4", "точный Turbo v4"),
        "exact Turbo and WAN": ("exact Turbo v4", "точный Turbo v4"),
        "local encoder": ("local encoder", "локальный энкодер"),
    }
    provider, hardware, series = name.split(" ", 2)
    en, ru = suffixes.get(series, (series, series))
    return f"{provider} {hardware} · {label(en, ru, russian)}"


def decorate(ax, title, labels, maximum, russian):
    ax.set_title(title, loc="left", fontweight="bold", pad=12)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(labels)-.5,-.5)
    ax.set_xlim(0, maximum * 1.20)
    ax.set_xlabel(label("Seconds", "Секунды", russian))
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#e3e8ec", linewidth=.8)
    ax.tick_params(axis="y", length=0)
    for spine in ("top", "left", "right"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color("#aab7c2")


def bars(ax, values, y, color, russian, precision=2):
    drawn = ax.barh(y, values, height=.32, color=color)
    numbers = [f"{v:.{precision}f}" for v in values]
    if russian:
        numbers = [n.replace(".", ",") for n in numbers]
    ax.bar_label(drawn, labels=numbers, padding=5, fontsize=10)


def save(fig, directory, name, title, footer, legend, left=.28):
    height = fig.get_figheight()
    fig.suptitle(title, x=.06, y=1-.18/height, ha="left", fontsize=18, fontweight="bold")
    fig.legend(*legend, loc="upper left", bbox_to_anchor=(.06, 1-.70/height), ncol=3, frameon=False)
    fig.text(.06, .15/height, footer, color="#566e80", fontsize=10, va="bottom")
    footer_margin = .92 + .25 * footer.count("\n")
    fig.subplots_adjust(left=left, right=.95, top=1-1.75/height, bottom=footer_margin/height, hspace=.76)
    fig.savefig(directory/f"{name}.png", facecolor="white", dpi=150)
    svg = directory/f"{name}.svg"
    fig.savefig(svg, facecolor="white", metadata={"Date": None})
    svg.write_text(
        "\n".join(line.rstrip() for line in svg.read_text(encoding="utf-8").splitlines()) + "\n",
        encoding="utf-8",
    )
    plt.close(fig)


def time_s(case):
    return case["warm_median_s"] or case["first_s"]


def formats(providers, directory, russian):
    selected = [p for p in providers if "official Krea 2" in p["label"] and "recheck" not in p["label"]]
    native = next(p for p in providers if p["label"] == "Colab L4 native BF16")
    keys = [
        ("bf16-stock-1mp", "BF16 source (FP16)", "BF16-исходник (FP16)"),
        ("fp8-stock-1mp", "FP8 scaled", "FP8 scaled"),
        ("int8-stock-1mp", "Our INT8 ConvRot", "Наш INT8 ConvRot"),
        ("int8-sm75-1mp", "Our INT8 + SM75", "Наш INT8 + SM75"),
        ("w4a4-stock-1mp", "Our W4A4 ConvRot", "Наш W4A4 ConvRot"),
        ("w4a4-sm75-1mp", "Our W4A4 + SM75", "Наш W4A4 + SM75"),
    ]
    panes = []
    for provider in selected:
        cases = provider["cases"]
        rows = [(label(en,ru,russian), cases[key]) for key,en,ru in keys if key in cases]
        if "L4" in provider["label"]:
            rows.insert(1,(label("Native BF16", "Нативный BF16", russian),native["cases"]["bf16-native-stock-1mp"]))
        panes.append((provider_label(provider["label"],russian),rows))
    limit = max(case["first_s"] for _,rows in panes for _,case in rows)
    fig,axes = plt.subplots(len(panes),1,figsize=(11,3.4*len(panes)+2.4),squeeze=False)
    for ax,(title,rows) in zip(axes[:,0],panes,strict=True):
        positions=np.arange(len(rows))
        decorate(ax,title,[name for name,_ in rows],limit,russian)
        bars(ax,[case["first_s"] for _,case in rows],positions-.18,COLD,russian)
        bars(ax,[time_s(case) for _,case in rows],positions+.18,STOCK,russian)
    legend=([Patch(color=COLD),Patch(color=STOCK)],
            [label("First job","Первый запуск",russian),label("Warm median","Прогретая медиана",russian)])
    save(fig,directory,"cloud-krea2-formats",label("Krea 2 Turbo · Checkpoint formats in the cloud","Krea 2 Turbo · Форматы чекпойнтов в облаке",russian),
         label("896 × 1152, 8 Euler steps. Warm median of three seeds. INT8 and W4A4 were converted from BF16.\n"
               "Kaggle format results are from the initial series. The corrected kernel comparison is shown separately.\n"
               "The independently converted W4A4 payload on L4 differs from the T4 payload.",
               "896 × 1152, 8 шагов Euler. Медиана трёх сидов. INT8 и W4A4 сконвертированы из BF16.\n"
               "Форматы Kaggle измерены в первой серии. Исправленное сравнение ядер приведено отдельно.\n"
               "Независимо сконвертированный на L4 W4A4 отличается по байтам от варианта T4.",russian),legend,left=.27)


def kernels(providers,directory,russian):
    groups=[]
    for provider in providers:
        if "local encoder" in provider["label"]:
            continue
        rows=[]
        for key,pair in sorted(provider["pairs"].items()):
            if key.startswith("wan-"):
                continue
            case=key.replace("-sm75","").replace("turbo-","v4 ").replace("w4a4","W4A4").replace("int8","INT8")
            for n in (1,2,3):
                case=case.replace(f"-{n}mp",f" · {n} "+label("MP","МП",russian))
            exact=sum(pair["rgb_exact"].values()); total=len(pair["rgb_exact"])
            rows.append((f'{case} ({exact}/{total} RGB)',pair["baseline_s"],pair["candidate_s"]))
        if rows:
            groups.append((provider_label(provider["label"],russian),rows))
    heights=[max(2.4,.62*len(rows)+.8) for _,rows in groups]
    fig,axes=plt.subplots(len(groups),1,figsize=(13,sum(heights)+2.6),squeeze=False,gridspec_kw={"height_ratios":heights})
    limit=max(max(a,b) for _,rows in groups for _,a,b in rows)
    for ax,(title,rows) in zip(axes[:,0],groups,strict=True):
        positions=np.arange(len(rows))
        decorate(ax,title,[name for name,_,_ in rows],limit,russian)
        bars(ax,[a for _,a,_ in rows],positions-.18,STOCK,russian)
        bars(ax,[b for _,_,b in rows],positions+.18,FAST,russian)
    legend=([Patch(color=STOCK),Patch(color=FAST)],
            [label("Our converted weights, native","Наши веса, нативное исполнение",russian),
             label("Same weights + SM75 kernels","Те же веса + ядра SM75",russian)])
    save(fig,directory,"cloud-krea2-kernels",label("Krea 2 · Additional CUDA kernel improvements on T4","Krea 2 · Дополнительное ускорение CUDA-ядрами на T4",russian),
         label("Fixed converted weights and seeds. 1 MP: warm median. 2/3 MP: one seed. Exact RGB includes first jobs.",
               "Веса и сиды фиксированы. 1 МП: прогретая медиана. 2/3 МП: один сид. RGB включает первый запуск.",russian),legend,left=.32)


def turbo_hardware(providers,local,directory,russian):
    candidates=[p for p in providers if "turbo-w4a4-stock-1mp" in p["cases"]]
    fig,axes=plt.subplots(3,1,figsize=(12,11.3),squeeze=False)
    for ax,res in zip(axes[:,0],("1mp","2mp","3mp"),strict=True):
        rows=[("RTX 2070 Super Mobile",local[res]["stock"]["time_s"],local[res]["sm75"]["time_s"])]
        for p in candidates:
            a=p["cases"].get(f"turbo-w4a4-stock-{res}")
            b=p["cases"].get(f"turbo-w4a4-sm75-{res}")
            if a:
                name=p["label"].split(" exact")[0]
                if "local encoder" in name:
                    name=label("Kaggle T4 · exact local encoder","Kaggle T4 · точный локальный энкодер",russian)
                rows.append((name,time_s(a),time_s(b) if b else None))
        title={"1mp":"896 × 1152","2mp":"1248 × 1600","3mp":"1536 × 1952"}[res]
        limit=max(v for _,a,b in rows for v in (a,b) if v is not None)
        decorate(ax,title,[r[0] for r in rows],limit,russian)
        bars(ax,[r[1] for r in rows],np.arange(len(rows))-.18,STOCK,russian,3)
        accelerated=[(i,r[2]) for i,r in enumerate(rows) if r[2] is not None]
        bars(ax,[v for _,v in accelerated],np.array([i for i,_ in accelerated])+.18,FAST,russian,3)
    legend=([Patch(color=STOCK),Patch(color=FAST)],
            [label("Our converted W4A4 · control","Наш W4A4 · контроль",russian),
             label("Same W4A4 + additional SM75 kernels","Те же веса + дополнительные ядра SM75",russian)])
    save(fig,directory,"cloud-turbo-v4-hardware",label("Our converted Turbo v4 W4A4 · Hardware comparison","Наш W4A4 Turbo v4 · Сравнение оборудования",russian),
         label("Same converted DiT and seeds. RTX control already includes our normalization and residual kernels.\n"
               "Encoders, precision and runtimes may differ. L4 uses native Ada execution.",
               "Одинаковые сконвертированные DiT и сиды. Контроль RTX уже включает наши ядра нормализации и остаточных связей.\n"
               "Энкодеры, точность и окружение могут различаться. На L4 используется нативный бэкенд Ada.",russian),legend,left=.32)


def wan(providers,directory,russian):
    groups=[]
    for p in providers:
        rows=[]
        for key,pair in sorted(p["pairs"].items()):
            if not key.startswith("wan-"):
                continue
            name=key.replace("wan-5b-fp8-sm75","5B FP8").replace("wan-5b-int8-sm75","5B INT8").replace("wan-a14b-sm75","A14B Q4_K_S")
            count=sum(pair["rgb_exact"].values())
            rows.append((f"{name} ({count}/2 RGB)",pair["baseline_s"],pair["candidate_s"]))
        if rows:
            groups.append((p["label"].split(" exact")[0].replace(" WAN",""),rows))
    fig,axes=plt.subplots(len(groups),1,figsize=(11,3.2*len(groups)+2.3),squeeze=False)
    limit=max(max(a,b) for _,rows in groups for _,a,b in rows)
    for ax,(title,rows) in zip(axes[:,0],groups,strict=True):
        y=np.arange(len(rows))
        decorate(ax,title,[name for name,_,_ in rows],limit,russian)
        bars(ax,[a for _,a,_ in rows],y-.18,STOCK,russian)
        bars(ax,[b for _,_,b in rows],y+.18,FAST,russian)
    legend=([Patch(color=STOCK),Patch(color=FAST)],[label("Stock attention","Штатное внимание",russian),label("Our SM75 attention","Наше внимание SM75",russian)])
    save(fig,directory,"cloud-wan-kernels",label("WAN 2.2 · Warm video generation on T4","WAN 2.2 · Прогретая генерация видео на T4",russian),
         label("Second job, one seed each. Labels count exact decoded videos. Separate traces: 356/356 pre-encode VAE frames matched.",
               "Второй запуск, один сид. Метки считают совпавшие RGB-видео. Отдельные трассы: 356/356 кадров VAE до кодирования совпали.",russian),legend,left=.26)


def main():
    data=json.loads((ROOT/"evidence/cloud-validation.json").read_bytes())
    local=json.loads((ROOT/"evidence/cloud/local-reference.json").read_bytes())["cases"]
    for russian in (False,True):
        directory=ROOT/"charts"/("ru" if russian else "")
        directory.mkdir(exist_ok=True)
        formats(data["providers"],directory,russian)
        kernels(data["providers"],directory,russian)
        turbo_hardware(data["providers"],local,directory,russian)
        wan(data["providers"],directory,russian)


if __name__ == "__main__":
    main()
