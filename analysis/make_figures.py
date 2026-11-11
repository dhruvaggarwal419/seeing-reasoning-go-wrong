"""Makes the result figures of the paper from saved run files (no model inference).

Reads  ../dgx_runs/runs/<stage>__<model>/summary.json (and math.jsonl for GraphWord and sample sizes)
Writes figures/fig_*.pdf and figures/_facts.json (the numbers quoted in captions).
Re-run at any time:  python3 make_figures.py
A figure (or a model inside a figure) is skipped when its data is not there yet.
The two schematic diagrams are made by figures/diagrams.py (draw.io).
"""
import glob, gzip, json, math, os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "..", "dgx_runs", "runs")
DATA = os.path.join(HERE, "..", "dgx_runs", "data")
OUT = os.path.join(HERE, "figures")
os.makedirs(OUT, exist_ok=True)

# Fixed model order and colour (validated categorical palette, light mode, slots 1-7).
MODELS = [
    ("Qwen3-4B", "Qwen3-4B", "#2a78d6"),
    ("Qwen3-8B", "Qwen3-8B", "#eb6834"),
    ("Qwen2.5-7B-Instruct", "Qwen2.5-7B", "#1baf7a"),
    ("Phi-3.5-mini-instruct", "Phi-3.5-mini", "#eda100"),
    ("Yi-1.5-9B-Chat", "Yi-1.5-9B", "#e87ba4"),
    ("Mistral-7B-Instruct-v0.3", "Mistral-7B", "#008300"),
    ("Llama-3.1-8B-Instruct", "Llama-3.1-8B", "#4a3aa7"),
]
NAME = {t: n for t, n, _ in MODELS}
COL = {t: c for t, _, c in MODELS}
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
GRAYS = ["#3d3d3a", "#7a7974", "#b0afa9", "#dad9d3"]  # parts of a whole (dark to light)
W1, W2 = 3.5, 7.16  # IEEE column and page width in inches

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42,
    "lines.linewidth": 1.4, "lines.markersize": 4.5, "errorbar.capsize": 0, "hatch.linewidth": 0.6,
    "savefig.dpi": 300,
})
FACTS = {}


# ------------------------------------------------------------------ helpers
def load(name):
    try:
        d = json.load(open(os.path.join(RUNS, name, "summary.json")))
    except Exception:
        return None
    # fixed answer parser: plain / ledger / ledger_sc accuracy from summary_rescored.json when it exists
    try:
        r = json.load(open(os.path.join(RUNS, name, "summary_rescored.json")))
        for k in ("plain", "ledger", "ledger_sc"):
            if r.get(k) is not None and isinstance(d.get(k), dict):
                d[k]["acc"] = r[k]
    except Exception:
        pass
    return d


_FM = None


def fm():
    """The project's answer parser and checker (read-only import of code/fb_math.py)."""
    global _FM
    if _FM is None:
        import sys
        sys.path.insert(0, os.path.join(HERE, "..", "code"))
        import fb_math
        _FM = fb_math
    return _FM


def g(x, *keys):
    for k in keys:
        if x is None:
            return None
        try:
            x = x[k]
        except (KeyError, IndexError, TypeError):
            return None
    return x


def jsonl(name):
    f = os.path.join(RUNS, name, "math.jsonl")
    if not os.path.exists(f):
        return None
    return [json.loads(l) for l in open(f) if l.strip()]


def n_math(name):
    r = jsonl(name)
    return len(r) if r else None


def wilson(p, n, z=1.96):
    if p is None or not n:
        return None
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def treat(ax_bar_kw, k, col):
    """Within-model measure k: 0 solid, 1 light, 2 hatched outline, 3 dotted outline."""
    if k == 0:
        return dict(facecolor=col, edgecolor=col, linewidth=0.5)
    if k == 1:
        return dict(facecolor=matplotlib.colors.to_rgba(col, 0.42), edgecolor=col, linewidth=0.5)
    if k == 2:
        return dict(facecolor="white", edgecolor=col, hatch="/////", linewidth=0.6)
    return dict(facecolor="white", edgecolor=col, hatch="....", linewidth=0.6)


SIGM = ["o", "s", "^", "D"]


def dot(k, col):
    """Within-model measure k as a marker: 0 filled circle, 1 light square, 2 open triangle."""
    if k == 0:
        return dict(markerfacecolor=col, markeredgecolor="white", markeredgewidth=0.6, markersize=5.5)
    if k == 1:
        return dict(markerfacecolor=matplotlib.colors.to_rgba(col, 0.45), markeredgecolor=col, markeredgewidth=0.7, markersize=4.8)
    return dict(markerfacecolor="white", markeredgecolor=col, markeredgewidth=1.0, markersize=5)


def dot_handles(labels, col=INK2):
    return [Line2D([0], [0], lw=0, marker=SIGM[i], label=l, **dot(i, col)) for i, l in enumerate(labels)]


def treat_handles(labels, col=INK2):
    return [Patch(label=l, **treat(None, i, col)) for i, l in enumerate(labels)]


def model_handles(tags, marker="o", line=True):
    return [Line2D([0], [0], color=COL[t], marker=marker, lw=1.4 if line else 0, markersize=4.5,
                   markeredgecolor="white", markeredgewidth=0.6, label=NAME[t]) for t in tags]


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("wrote", name)


def skip(name, why):
    print("skip", name, "-", why)


def present(prefix, path=()):
    return [t for t, _, _ in MODELS if g(load(f"{prefix}__{t}"), *path) is not None]


def chance(ax, y=0.5):
    ax.axhline(y, color=MUTED, lw=0.7, ls=(0, (3, 2)), zorder=1)


def rotate(ax, deg=40):
    for lab in ax.get_xticklabels():
        lab.set_rotation(deg)
        lab.set_ha("right")
        lab.set_rotation_mode("anchor")


# ------------------------------------------------------------------ 1 monitor AUROC with CIs
def fig_monitor():
    tags = present("mboot", ("y_next", "test_in", "probe"))
    if not tags:
        return skip("fig_monitor_auroc", "no mboot")
    panels = [("y_next", "test_in", "(a) Wrong value soon,\nseen families"),
              ("y_next", "test_ood_circuit", "(b) Wrong value soon,\nunseen circuit family"),
              ("y_next_dep", "test_in", "(c) Skipped step soon,\nseen families"),
              ("y_final", "test_in", "(d) Wrong final answer,\nseen families")]
    sig = [("probe", "Hidden-state probe"), ("combo", "Confidence combination"), ("entropy", "Entropy")]
    fig, axs = plt.subplots(1, 4, figsize=(W2, 2.35), sharey=True)
    bw = 0.26
    for ax, (tgt, sp, title) in zip(axs, panels):
        for i, t in enumerate(tags):
            b = g(load(f"mboot__{t}"), tgt, sp)
            for k, (key, _) in enumerate(sig):
                v, c = g(b, key, "auc"), g(b, key, "ci")
                if v is None:
                    continue
                x = i + (k - 1) * bw
                if c:
                    ax.plot([x, x], c, color=COL[t], lw=0.9, zorder=2)
                ax.plot(x, v, SIGM[k], zorder=3, **dot(k, COL[t]))
        chance(ax)
        ax.set_xticks(range(len(tags)))
        ax.set_xticklabels([NAME[t] for t in tags])
        rotate(ax)
        ax.set_title(title, loc="left")
        ax.set_ylim(0.3, 1.0)
    axs[0].set_ylabel("AUROC (95% bootstrap CI)")
    fig.legend(handles=dot_handles([s for _, s in sig]), loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.03, 1, 1), w_pad=0.6)
    save(fig, "fig_monitor_auroc")
    FACTS["monitor"] = {NAME[t]: {f"{tgt}|{sp}": {k: g(load(f"mboot__{t}"), tgt, sp, k, "auc") for k, _ in sig} | {"n": g(load(f"mboot__{t}"), tgt, sp, "n")}
                                  for tgt, sp, _ in panels} for t in tags}


# ------------------------------------------------------------------ 2 layer and C sweep
def fig_sweep():
    tags = present("mboot", ("y_next", "test_in", "sweep"))
    if not tags:
        return skip("fig_layer_sweep", "no sweep")
    panels = [("y_next", "test_in", "(a) Wrong value within 3,\nseen families"),
              ("y_next", "test_ood_circuit", "(b) Wrong value within 3,\nunseen circuit family"),
              ("y_final", "test_in", "(c) Wrong final answer,\nseen families")]
    fig, axs = plt.subplots(1, 4, figsize=(W2, 2.2), sharey=True)
    for ax, (tgt, sp, title) in zip(axs, panels):
        for t in tags:
            sw = g(load(f"mboot__{t}"), tgt, sp, "sweep") or {}
            layers = sorted({int(k.split("|")[0]) for k in sw if k[0].isdigit()})
            ys = [sw.get(f"{L}|C0.01") for L in layers]
            ax.plot(range(1, len(layers) + 1), ys, color=COL[t], marker="o", markeredgecolor="white", markeredgewidth=0.6)
        chance(ax)
        ax.set_xticks([1, 2, 3, 4])
        ax.set_xticklabels(["1/4", "1/2", "3/4", "last"])
        ax.set_xlabel("Layer (share of depth)")
        ax.set_title(title, loc="left")
    ax = axs[3]
    Cs = [0.001, 0.01, 0.1, 1.0]
    for t in tags:
        b = g(load(f"mboot__{t}"), "y_next", "test_in")
        L = g(b, "fixed_probe", 0)
        ys = [g(b, "sweep", f"{L}|C{c}") for c in Cs]
        ax.plot(Cs, ys, color=COL[t], marker="o", markeredgecolor="white", markeredgewidth=0.6)
    chance(ax)
    ax.set_xscale("log")
    ax.set_xticks(Cs)
    ax.set_xticklabels(["0.001", "0.01", "0.1", "1"])
    ax.minorticks_off()
    ax.set_xlabel("Inverse penalty C")
    ax.set_title("(d) Wrong value within 3,\nseen families, best layer", loc="left")
    axs[0].set_ylabel("AUROC")
    axs[0].set_ylim(0.3, 1.0)
    fig.legend(handles=model_handles(tags), loc="lower center", ncol=len(tags), bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout(rect=(0, 0.04, 1, 1), w_pad=0.6)
    save(fig, "fig_layer_sweep")


# ------------------------------------------------------------------ 3 early warning operating points
def fig_early_warning():
    tags = present("mmon", ("early_warning", "test_in", "0.1"))
    if not tags:
        return skip("fig_early_warning", "no mmon")
    fig, axs = plt.subplots(1, 3, figsize=(W2, 2.35), gridspec_kw=dict(width_ratios=[1, 1, 1.15]))
    alphas = ["0.05", "0.1", "0.2"]
    for ax, sp, title in ((axs[0], "test_in", "(a) Seen families"), (axs[1], "test_ood_circuit", "(b) Unseen circuit family")):
        for t in tags:
            ew = g(load(f"mmon__{t}"), "early_warning", sp) or {}
            xs = [g(ew, a, "false_alarm_clean") for a in alphas]
            ys = [g(ew, a, "recall_divergent") for a in alphas]
            if None in xs:
                continue
            ax.plot(xs, ys, color=COL[t], marker="o", markeredgecolor="white", markeredgewidth=0.6)
        ax.plot([0, 1], [0, 1], color=MUTED, lw=0.7, ls=(0, (3, 2)), zorder=1)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.grid(True, axis="both")
        ax.set_xlabel("False alarms on clean CoTs")
        ax.set_title(title, loc="left")
    axs[0].set_ylabel("Recall of diverging CoTs")
    ax = axs[2]
    bw = 0.38
    for i, t in enumerate(tags):
        for k, sp in enumerate(("test_in", "test_ood_circuit")):
            v = g(load(f"mmon__{t}"), "early_warning", sp, "0.1", "mean_lead")
            if v is not None:
                ax.bar(i + (k - 0.5) * bw, v, bw * 0.92, **treat(None, k, COL[t]), zorder=2)
    ax.set_xticks(range(len(tags)))
    ax.set_xticklabels([NAME[t] for t in tags])
    rotate(ax)
    ax.set_ylabel("Mean lead (statements)")
    ax.set_title("(c) Lead before first wrong value", loc="left")
    ax.legend(handles=treat_handles(["Seen families", "Circuit"]), loc="upper left", ncol=2, handlelength=1.2, columnspacing=0.8)
    ax.set_ylim(0, 1.3 * ax.get_ylim()[1])
    fig.legend(handles=model_handles(tags), loc="lower center", ncol=len(tags), bbox_to_anchor=(0.36, -0.07))
    fig.tight_layout(rect=(0, 0.04, 1, 1), w_pad=1.0)
    save(fig, "fig_early_warning")
    FACTS["ew"] = {NAME[t]: g(load(f"mmon__{t}"), "early_warning", "test_in", "0.1") for t in tags}
    FACTS["ew_circ"] = {NAME[t]: g(load(f"mmon__{t}"), "early_warning", "test_ood_circuit", "0.1") for t in tags}


# ------------------------------------------------------------------ 4 where to go back
POL2 = [("frac_0", "0%\n(restart)"), ("frac_25", "25%"), ("frac_50", "50%"), ("frac_75", "75%"),
        ("back2", "w$-$2"), ("warn", "w\n(warned)"), ("dep_cut", "Skip\noracle"), ("val_cut", "Value\noracle")]


def fig_where_back():
    PFX = "mint3"  # equal token budget (the mint2 study gave late cuts more tokens; withdrawn)
    tags = present(PFX, ("in", "warn", "gain"))
    if not tags:
        return skip("fig_where_back", "no mint2")
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.4), gridspec_kw=dict(width_ratios=[2.1, 1]))
    ax = axs[0]
    nm = len(tags)
    bw = 0.8 / nm
    for j, t in enumerate(tags):
        s = g(load(f"{PFX}__{t}"), "in")
        for i, (k, _) in enumerate(POL2):
            v, c = g(s, k, "gain"), g(s, k, "gain_ci")
            if v is None:
                continue
            x = i + (j - (nm - 1) / 2) * bw
            ax.errorbar(x, v, yerr=[[v - c[0]], [c[1] - v]] if c else None, fmt="o", color=COL[t], ecolor=COL[t],
                        elinewidth=1.0, markeredgecolor="white", markeredgewidth=0.6, zorder=3)
    ax.axhline(0, color=MUTED, lw=0.7, zorder=1)
    ax.axvline(5.5, color=GRID, lw=0.8, zorder=0)
    ax.set_xticks(range(len(POL2)))
    ax.set_xticklabels([l for _, l in POL2])
    ax.set_xlabel("Cut point: share of the way to the warning w, or an oracle using the true graph")
    ax.set_ylabel("Accuracy gain over original CoT")
    ax.set_title("(a) Gain with 4 voted continuations (95% bootstrap CI)", loc="left")
    ax = axs[1]
    for t in tags:
        ab = g(load(f"{PFX}__{t}"), "in", "acc_by_cut_position") or {}
        bins = sorted(ab)
        xs = [float(b.split("-")[0]) + 0.1 for b in bins]
        ys = [ab[b][0] for b in bins]
        ax.plot(xs, ys, color=COL[t], marker="o", markeredgecolor="white", markeredgewidth=0.6)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xticks([0.1, 0.3, 0.5, 0.7, 0.9])
    ax.set_xlabel("Cut position (share of CoT kept)")
    ax.set_ylabel("Accuracy after repair")
    ax.set_title("(b) Accuracy by cut position", loc="left")
    fig.legend(handles=model_handles(tags, line=False), loc="lower center", ncol=nm, bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout(rect=(0, 0.04, 1, 1), w_pad=1.2)
    save(fig, "fig_where_back")
    FACTS[PFX] = {NAME[t]: {k: (g(load(f"{PFX}__{t}"), "in", k, "gain"), g(load(f"{PFX}__{t}"), "in", k, "n")) for k, _ in POL2}
                      | {"base": g(load(f"{PFX}__{t}"), "in", "warn", "base_acc_same_cots"),
                         "bins": g(load(f"{PFX}__{t}"), "in", "acc_by_cut_position")} for t in tags}
    FACTS[PFX + "_missing"] = [NAME[t] for t, _, _ in MODELS if t not in tags]


# ------------------------------------------------------------------ 5/6 accuracy vs tokens small multiples
MARK = ["o", "s", "^", "D", "v", "P", "X"]


def small_multiples(name, tags, getter, methods, xlabel, logx, ncol=3, base_key=None, title_fn=None):
    nr = math.ceil(len(tags) / ncol)
    fig, axs = plt.subplots(nr, ncol, figsize=(W2, 1.75 * nr + 0.45), sharey=True, squeeze=False)
    for idx, t in enumerate(tags):
        ax = axs[idx // ncol][idx % ncol]
        n = None
        for k, (key, lab) in enumerate(methods):
            acc, tok, n = getter(t, key)
            if acc is None or tok is None:
                continue
            ci = wilson(acc, n)
            if key == base_key:
                ax.axhline(acc, color=COL[t], lw=0.8, ls=(0, (3, 2)), zorder=1)
                continue
            ax.errorbar(max(tok, 1), acc, yerr=[[acc - ci[0]], [ci[1] - acc]] if ci else None, fmt=MARK[k], color=COL[t],
                        ecolor=COL[t], elinewidth=0.8, markersize=5, markeredgecolor="white", markeredgewidth=0.5, zorder=3)
        if logx:
            ax.set_xscale("log")
            ax.set_xlim(*logx)
            ax.set_xticks([100, 200, 500, 1000])
            ax.set_xticklabels(["100", "200", "500", "1000"])
            ax.minorticks_off()
        ax.set_title(title_fn(t) if title_fn else NAME[t], loc="left")
        ax.grid(True, axis="both")
        if idx % ncol == 0:
            ax.set_ylabel("Accuracy")
        if idx + ncol >= len(tags) and ncol == 1:
            ax.set_xlabel(xlabel)
    for idx in range(len(tags), nr * ncol):
        axs[idx // ncol][idx % ncol].axis("off")
    hs = []
    for k, (key, lab) in enumerate(methods):
        if key == base_key:
            hs.append(Line2D([0], [0], color=INK2, lw=0.8, ls=(0, (3, 2)), label=lab))
        else:
            hs.append(Line2D([0], [0], color=INK2, marker=MARK[k], lw=0, markersize=5, label=lab))
    fig.supxlabel(xlabel, fontsize=8, y=0.085 if nr > 1 else 0.13)
    fig.legend(handles=hs, loc="lower center", ncol=len(methods), bbox_to_anchor=(0.5, -0.01), handletextpad=0.3, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0.08 if nr > 1 else 0.14, 1, 1), h_pad=0.8, w_pad=0.6)
    save(fig, name)


def fig_repair():
    tags = present("mint", ("in", "base", "acc"))
    if not tags:
        return skip("fig_repair_first", "no mint")
    methods = [("base", "Original CoT (no repair)"), ("warn_resample", "Warned resample"), ("warn_verify", "Warned verify"),
               ("restart", "Restart"), ("random_cut", "Random cut"), ("oracle_cut", "Oracle cut")]

    def getter(t, key):
        it = g(load(f"mint__{t}"), "in")
        return g(it, key, "acc"), g(it, key, "extra_tokens"), g(it, "n")
    tf = lambda t: f"{NAME[t]} (n={g(load(f'mint__{t}'), 'in', 'n')}, warned {g(load(f'mint__{t}'), 'in', 'n_warned')})"
    small_multiples("fig_repair_first", tags, getter, methods, "Mean extra tokens per CoT", False, base_key="base", title_fn=tf)
    FACTS["mint"] = {NAME[t]: {k: g(load(f"mint__{t}"), "in", k, "acc") for k, _ in methods} | {"n": g(load(f"mint__{t}"), "in", "n")} for t in tags}


GSM_METHODS = [("plain", "Plain"), ("plain_sc", "Plain SC (5)"), ("ledger", "Ledger"), ("ledger_sc", "Ledger SC (5)"),
               ("repair", "Ledger + repair"), ("restart", "Ledger + restart")]


def fig_gsm_tokens():
    tags = present("math", ("ledger", "acc"))
    if not tags:
        return skip("fig_gsm_tokens", "no math")

    def getter(t, key):
        m = load(f"math__{t}")
        return g(m, key, "acc"), g(m, key, "tokens"), n_math(f"math__{t}")
    small_multiples("fig_gsm_tokens", tags, getter, GSM_METHODS, "Mean generated tokens per problem (log scale)", (70, 1600),
                    title_fn=lambda t: f"{NAME[t]} (n={n_math(f'math__{t}')})")
    FACTS["gsm"] = {NAME[t]: {k: (g(load(f"math__{t}"), k, "acc"), g(load(f"math__{t}"), k, "tokens")) for k, _ in GSM_METHODS} for t in tags}


# ------------------------------------------------------------------ 7 datasets x models heatmap
DSETS = [("", "GSM8K"), ("__svamp", "SVAMP"), ("__asdiv", "ASDiv"), ("__gsm_hard", "GSM-Hard"), ("__graphword", "GraphWord")]


def fig_datasets():
    tags = [t for t, _, _ in MODELS if load(f"math__{t}") is not None]
    if not tags:
        return skip("fig_datasets_grid", "no math")
    meths = [("plain", "(a) Plain CoT"), ("ledger", "(b) Ledger"), ("repair", "(c) Ledger + repair"), ("verified_correct", "(d) Verified-correct rate")]
    fig, axs = plt.subplots(1, 4, figsize=(W2, 0.32 * len(tags) + 1.0), sharey=True)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("blue", ["#eef4fc", "#2a78d6", "#0d3a73"])
    for ax, (key, title) in zip(axs, meths):
        for i, t in enumerate(tags):
            for j, (sfx, dn) in enumerate(DSETS):
                m = load(f"math__{t}{sfx}")
                v = g(m, key, "acc") if key != "verified_correct" else g(m, key)
                if v is None:
                    ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor="#f3f2ef", edgecolor="white", lw=1.5))
                    ax.text(j, i, "n/a", ha="center", va="center", color=MUTED, fontsize=6.5)
                    continue
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor=cmap((v - 0.3) / 0.7), edgecolor="white", lw=1.5))
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.8, color="white" if v > 0.62 else INK)
        ax.set_xlim(-0.5, len(DSETS) - 0.5)
        ax.set_ylim(len(tags) - 0.5, -0.5)
        ax.set_xticks(range(len(DSETS)))
        ax.set_xticklabels([d for _, d in DSETS])
        rotate(ax)
        ax.set_yticks(range(len(tags)))
        ax.set_yticklabels([NAME[t] for t in tags])
        ax.grid(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_visible(False)
        ax.tick_params(length=0)
        ax.set_title(title, loc="left")
    fig.tight_layout(w_pad=0.4)
    save(fig, "fig_datasets_grid")
    FACTS["ds"] = {NAME[t]: {dn: {k: (g(load(f"math__{t}{s}"), k, "acc") if k != "verified_correct" else g(load(f"math__{t}{s}"), k))
                                  for k, _ in meths} | {"n": n_math(f"math__{t}{s}")} for s, dn in DSETS if load(f"math__{t}{s}")} for t in tags}


# ------------------------------------------------------------------ 8 checker
WHY = [("arithmetic", "Arithmetic"), ("grounding", "Grounding"), ("order", "Order"), ("unparsable", "Unparsable"), ("no_answer", "No answer")]


def row_dots(ax, tags):
    """Coloured model dots at the left edge of horizontal bar rows."""
    for i, t in enumerate(tags):
        ax.plot(-0.035, i, "o", color=COL[t], markersize=4.5, transform=ax.get_yaxis_transform(), clip_on=False)


def fig_checker():
    tags = present("math", ("acc_when_flagged",))
    if not tags:
        return skip("fig_checker", "no math")
    fig, axs = plt.subplots(1, 2, figsize=(W2, 0.3 * len(tags) + 1.05), gridspec_kw=dict(width_ratios=[1, 1.25]))
    ax = axs[0]
    for i, t in enumerate(tags):
        m = load(f"math__{t}")
        a, b = g(m, "acc_when_flagged"), g(m, "acc_when_not_flagged")
        ax.plot([a, b], [i, i], color=COL[t], lw=1.4, zorder=2)
        ax.plot(b, i, "o", color=COL[t], markeredgecolor="white", markeredgewidth=0.6, markersize=5.5, zorder=3)
        ax.plot(a, i, "o", markerfacecolor="white", markeredgecolor=COL[t], markeredgewidth=1.2, markersize=5, zorder=3)
        ax.text(1.02, i, f"{g(m, 'flag_rate'):.2f}", va="center", ha="left", fontsize=7, color=INK2, transform=ax.get_yaxis_transform())
    ax.text(1.02, -0.85, "Flag\nrate", va="bottom", ha="left", fontsize=7, color=INK2, transform=ax.get_yaxis_transform())
    ax.set_yticks(range(len(tags)))
    ax.set_yticklabels([NAME[t] for t in tags])
    ax.set_ylim(len(tags) - 0.5, -0.6)
    ax.set_xlim(0, 1)
    ax.grid(True, axis="x")
    ax.grid(False, axis="y")
    ax.set_xlabel("Ledger accuracy on GSM8K")
    ax.set_title("(a) Accuracy by checker flag", loc="left", pad=14)
    ax.legend(handles=[Line2D([0], [0], lw=0, marker="o", markerfacecolor="white", markeredgecolor=INK2, markeredgewidth=1.2, label="Flagged"),
                       Line2D([0], [0], lw=0, marker="o", markerfacecolor=INK2, markeredgecolor="white", markersize=5.5, label="Not flagged")],
              loc="upper center", bbox_to_anchor=(0.45, -0.28), ncol=2)
    ax = axs[1]
    for i, t in enumerate(tags):
        w = g(load(f"math__{t}"), "why") or {}
        tot = sum(w.values()) or 1
        left = 0
        for k, (key, lab) in enumerate(WHY):
            v = w.get(key, 0) / tot
            if v <= 0:
                continue
            if k < 4:
                ax.barh(i, v, 0.62, left=left, color=GRAYS[k], edgecolor="white", linewidth=1.0)
            else:
                ax.barh(i, v, 0.62, left=left, facecolor="white", edgecolor=GRAYS[1], hatch="/////", linewidth=0.5)
            if v >= 0.12:
                ax.text(left + v / 2, i, f"{v:.2f}", ha="center", va="center", fontsize=6.5, color="white" if k < 2 else INK)
            left += v
        ax.text(1.02, i, str(tot), va="center", ha="left", fontsize=7, color=INK2, transform=ax.get_yaxis_transform())
    ax.text(1.02, -0.85, "Flagged\nledgers", va="bottom", ha="left", fontsize=7, color=INK2, transform=ax.get_yaxis_transform())
    ax.set_yticks(range(len(tags)))
    ax.set_yticklabels([NAME[t] for t in tags])
    ax.set_ylim(len(tags) - 0.5, -0.6)
    ax.set_xlim(0, 1)
    ax.grid(False)
    ax.set_xlabel("Share of flagged ledgers")
    ax.set_title("(b) Rule that fails first", loc="left", pad=14)
    hs = [Patch(color=GRAYS[k], label=l) for k, (_, l) in enumerate(WHY[:4])] + \
         [Patch(facecolor="white", edgecolor=GRAYS[1], hatch="/////", label=WHY[4][1])]
    ax.legend(handles=hs, loc="upper center", bbox_to_anchor=(0.45, -0.28), ncol=5, handlelength=1.2, columnspacing=0.8)
    fig.tight_layout(w_pad=3.5)
    save(fig, "fig_checker")
    FACTS["checker"] = {NAME[t]: {k: g(load(f"math__{t}"), k) for k in ("flag_rate", "acc_when_flagged", "acc_when_not_flagged", "why")} for t in tags}


# ------------------------------------------------------------------ 9 error injection
def fig_injection():
    sets = [("", "(a) GSM8K"), ("__graphword", "(b) GraphWord")]
    tagsets = [[t for t, _, _ in MODELS if load(f"mathdtmi2__{t}{s}") is not None] for s, _ in sets]
    if not tagsets[0]:
        return skip("fig_injection", "no mathdtmi")
    meas = [("hit_rate", "Follow"), ("revert_rate", "Revert"), ("leak_rate", "Leak")]
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.3), gridspec_kw=dict(width_ratios=[max(len(x), 1) + 0.6 for x in tagsets]), sharey=True)
    bw = 0.27
    for ax, (s, title), tags in zip(axs, sets, tagsets):
        for i, t in enumerate(tags):
            d = load(f"mathdtmi2__{t}{s}")
            for k, (key, _) in enumerate(meas):
                ax.bar(i + (k - 1) * bw, d[key], bw * 0.92, **treat(None, k, COL[t]), zorder=2)
        ax.set_xticks(range(len(tags)))
        ax.set_xticklabels([f"{NAME[t]}\nn={load(f'mathdtmi2__{t}{s}')['n']}" for t in tags])
        ax.tick_params(axis="x", labelsize=7)
        ax.set_title(title, loc="left")
        ax.set_ylim(0, 1)
        ax.set_xlim(-0.6, len(tags) - 0.4)
    axs[0].set_ylabel("Share of later lines")
    fig.legend(handles=treat_handles([l for _, l in meas]), loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.05, 1, 1), w_pad=1.0)
    save(fig, "fig_injection")
    FACTS["psl"] = {f"{NAME[t]}{s}": load(f"mathdtmi2__{t}{s}") for (s, _), tags in zip(sets, tagsets) for t in tags}


# ------------------------------------------------------------------ 10 anatomy
def fig_anatomy():
    expl = None
    try:
        expl = json.load(open(os.path.join(RUNS, "_explain", "explain.json")))
    except Exception:
        pass
    tags = [t for t, _, _ in MODELS if g(expl, t, "synthetic", "wrong_answer_anatomy") is not None]
    if not tags:
        return skip("fig_anatomy", "no explain")
    parts = [("omission", "Omission"), ("wrong_value", "Wrong value"), ("unfaithful_final", "Unfaithful final")]
    fig, ax = plt.subplots(figsize=(W1, 0.27 * len(tags) + 0.95))
    for i, t in enumerate(tags):
        s = g(expl, t, "synthetic")
        an = s["wrong_answer_anatomy"]
        left = 0
        for k, (key, _) in enumerate(parts):
            v = an.get(key) or 0
            ax.barh(i, v, 0.62, left=left, color=GRAYS[k * 1 if k < 2 else 3], edgecolor="white", linewidth=1.0)
            if v >= 0.1:
                ax.text(left + v / 2, i, f"{v:.2f}", ha="center", va="center", fontsize=6.8, color="white" if k == 0 else INK)
            left += v
        nwrong = round(s["n"] * (1 - s["acc"]))
        ax.text(1.02, i, str(nwrong), va="center", ha="left", fontsize=7, color=INK2, transform=ax.get_yaxis_transform())
    ax.text(1.02, -0.8, "Wrong\nanswers", va="bottom", ha="left", fontsize=7, color=INK2, transform=ax.get_yaxis_transform())
    ax.set_yticks(range(len(tags)))
    ax.set_yticklabels([NAME[t] for t in tags])
    ax.set_ylim(len(tags) - 0.5, -0.6)
    ax.set_xlim(0, 1)
    ax.grid(False)
    ax.set_xlabel("Share of wrong final answers")
    hs = [Patch(color=GRAYS[k if k < 2 else 3], label=l) for k, (_, l) in enumerate(parts)]
    ax.legend(handles=hs, loc="upper center", bbox_to_anchor=(0.45, -0.3), ncol=3, handlelength=1.2, columnspacing=0.8)
    fig.tight_layout()
    save(fig, "fig_anatomy")
    FACTS["anatomy"] = {NAME[t]: g(expl, t, "synthetic") for t in tags}


# ------------------------------------------------------------------ 11 silent computation and lookahead
def fig_silent():
    tags = present("mmulti", ("silent_computation",))
    ltags = [t for t, _, _ in MODELS if load(f"msilent__{t}") is not None]
    if not tags and not ltags:
        return skip("fig_silent", "no mmulti / msilent")
    fig, axs = plt.subplots(1, 4, figsize=(W2, 2.3), gridspec_kw=dict(width_ratios=[1, 1, 1, 1]))
    for ax, fam, title in ((axs[0], "lis", "(a) LIS"), (axs[1], "circuit_value", "(b) Circuit value")):
        for i, t in enumerate(tags):
            s = g(load(f"mmulti__{t}"), "silent_computation", fam)
            if not s:
                continue
            w, nw = s["written_exact"], s["never_written_exact"]
            ax.plot([i, i], [nw, w], color=COL[t], lw=1.4, zorder=2)
            ax.plot(i, w, "o", color=COL[t], markeredgecolor="white", markeredgewidth=0.6, markersize=5.5, zorder=3)
            ax.plot(i, nw, "o", markerfacecolor="white", markeredgecolor=COL[t], markeredgewidth=1.2, markersize=5, zorder=3)
        ax.set_xticks(range(len(tags)))
        ax.set_xticklabels([NAME[t] for t in tags])
        rotate(ax)
        ax.set_ylim(0, 1.02)
        ax.set_title(title + ": written vs\nnever-written values", loc="left")
    axs[0].set_ylabel("Exact decode rate of value")
    for ax, fam, title in ((axs[2], "lis", "(c) LIS: values k\nstatements ahead"), (axs[3], "shortest_path", "(d) Shortest path: values\nk statements ahead")):
        for t in ltags:
            s = load(f"msilent__{t}")
            L = g(load(f"mmon__{t}"), "best_layer")
            lay = g(s, fam, f"L{L}")
            if lay is None:
                continue
            ks = [1, 2, 3]
            ys = [g(lay, f"k{k}", "probe_exact") - g(lay, f"k{k}", "baseline_exact") for k in ks]
            ax.plot(ks, ys, color=COL[t], marker="o", markeredgecolor="white", markeredgewidth=0.6)
        ax.axhline(0, color=MUTED, lw=0.7, zorder=1)
        ax.set_xticks([1, 2, 3])
        ax.set_xlabel("Statements ahead (k)")
        ax.set_title(title, loc="left")
    axs[2].set_ylabel("Probe minus baseline")
    lo = min(axs[2].get_ylim()[0], axs[3].get_ylim()[0]); hi = max(axs[2].get_ylim()[1], axs[3].get_ylim()[1])
    lim = max(abs(lo), abs(hi))
    for ax in axs[2:]:
        ax.set_ylim(-lim, lim)
    fig.legend(handles=model_handles(sorted(set(tags) | set(ltags), key=[m[0] for m in MODELS].index)), loc="lower center", ncol=7, bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout(rect=(0, 0.04, 1, 1), w_pad=0.8)
    save(fig, "fig_silent")
    FACTS["silent"] = {NAME[t]: g(load(f"mmulti__{t}"), "silent_computation") for t in tags}
    look = {}
    for t in ltags:
        L = g(load(f"mmon__{t}"), "best_layer")
        look[NAME[t]] = {fam: {k: g(load(f"msilent__{t}"), fam, f"L{L}", k) for k in ("k0", "k1", "k2", "k3")} for fam in ("lis", "shortest_path")}
    FACTS["lookahead"] = look


# ------------------------------------------------------------------ 12 transfer
def fig_transfer():
    tags = [t for t, _, _ in MODELS if load(f"mdomain__{t}") is not None or load(f"mathmon__{t}") is not None]
    if not tags:
        return skip("fig_transfer", "no mdomain")

    def bestp(d, pre):
        v = [x for k, x in (d or {}).items() if k.startswith(pre) and x is not None]
        return max(v) if v else None
    sets = [("Seen\nfamilies", lambda t: g(load(f"mdomain__{t}"), "raw", "test_in")),
            ("Circuit\n(raw)", lambda t: g(load(f"mdomain__{t}"), "raw", "circuit")),
            ("Circuit\n(family\ncentred)", lambda t: g(load(f"mdomain__{t}"), "fam_center", "circuit")),
            ("Circuit\n(leave one\nfamily out)", lambda t: g(load(f"mmulti__{t}"), "lofo", "circuit_value", "raw")),
            ("Circuit\n(in-house\nprobe)", lambda t: g(load(f"mdomain__{t}"), "circuit_inhouse")),
            ("GSM8K\n(graph probe\nre-std.)", lambda t: g(load(f"mathmon__{t}"), "auroc", "y_next", "transfer_graph_monitor_restd")),
            ("GSM8K\n(confidence\ncombo)", lambda t: g(load(f"mathmon__{t}"), "auroc", "y_next", "confidence_combo")),
            ("GSM8K\n(in-house\nprobe)", lambda t: bestp(g(load(f"mathmon__{t}"), "auroc", "y_next"), "probe_gsm8k"))]
    fig, ax = plt.subplots(figsize=(W2, 2.45))
    nm = len(tags)
    bw = 0.8 / nm
    for j, t in enumerate(tags):
        for i, (_, fn) in enumerate(sets):
            v = fn(t)
            if v is None:
                continue
            ax.plot(i + (j - (nm - 1) / 2) * bw, v, "o", color=COL[t], markeredgecolor="white", markeredgewidth=0.6, markersize=5.5, zorder=3)
    chance(ax)
    for x in (0.5, 4.5):
        ax.axvline(x, color=GRID, lw=0.8, zorder=0)
    ax.text(2.5, 0.985, "Synthetic: circuit family, unseen by the monitor", ha="center", va="top", fontsize=7, color=INK2,
            transform=ax.get_xaxis_transform())
    ax.text(6.0, 0.985, "Real maths: GSM8K ledger lines", ha="center", va="top", fontsize=7, color=INK2, transform=ax.get_xaxis_transform())
    ax.set_xticks(range(len(sets)))
    ax.set_xticklabels([s for s, _ in sets])
    ax.set_ylabel("AUROC, wrong value within 3")
    ax.set_ylim(0.3, 0.92)
    ax.set_xlim(-0.6, len(sets) - 0.4)
    ax.legend(handles=model_handles(tags, line=False), loc="upper center", bbox_to_anchor=(0.5, -0.38), ncol=nm)
    fig.tight_layout()
    save(fig, "fig_transfer")
    FACTS["transfer"] = {NAME[t]: {s.replace("\n", " "): fn(t) for s, fn in sets} for t in tags}


# ------------------------------------------------------------------ 13 PRM baseline
def fig_prm():
    tags = [t for t, _, _ in MODELS if load(f"prm__{t}") is not None]
    if not tags:
        return skip("fig_prm", "no prm")

    def bestp(d):
        v = [x for k, x in (d or {}).items() if k.startswith("probe_gsm8k") and x is not None]
        return max(v) if v else None
    fig, axs = plt.subplots(1, len(tags), figsize=(W1 * (1 if len(tags) == 1 else 0.85 * len(tags)), 2.35), squeeze=False)
    for ax, t in zip(axs[0], tags):
        pr, mm = load(f"prm__{t}"), g(load(f"mathmon__{t}"), "auroc")
        rows = [("Failing line within 3", None, None),
                ("  Hidden-state probe", bestp(g(mm, "y_next")), "own"),
                ("  Confidence combo", g(mm, "y_next", "confidence_combo"), "own"),
                ("  PRM step score", g(pr, "y_next", "prm_step"), "prm"),
                ("  PRM min so far", g(pr, "y_next", "prm_min_so_far"), "prm"),
                ("Wrong final answer (per line)", None, None),
                ("  Hidden-state probe", bestp(g(mm, "y_final")), "own"),
                ("  Confidence combo", g(mm, "y_final", "confidence_combo"), "own"),
                ("  PRM min so far", g(pr, "y_final", "prm_min_so_far"), "prm"),
                (f"Wrong answer (per CoT, n={g(pr, 'cot_level_wrong_answer', 'n')})", None, None),
                ("  PRM min over CoT", g(pr, "cot_level_wrong_answer", "prm_min"), "prm"),
                ("  Checker flag", g(pr, "cot_level_wrong_answer", "checker_flag"), "own")]
        for i, (lab, v, kind) in enumerate(rows):
            if kind is None:
                continue
            ax.barh(i, v - 0.5, 0.62, left=0.5, color=COL[t] if kind == "own" else GRAYS[1], zorder=2)
            ax.text(v + 0.01, i, f"{v:.2f}", va="center", ha="left", fontsize=7, color=INK2)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([r[0] for r in rows])
        for lab, (_, _, kind) in zip(ax.get_yticklabels(), rows):
            if kind is None:
                lab.set_fontweight("bold")
                lab.set_color(INK)
        ax.set_ylim(len(rows) - 0.5, -0.5)
        ax.set_xlim(0.5, 1.0)
        ax.grid(True, axis="x")
        ax.grid(False, axis="y")
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("AUROC (bars start at chance, 0.5)")
        ax.set_title(f"{NAME[t]}, GSM8K test half, {g(pr, 'n_test')} lines", loc="right")
    hs = [Patch(color=COL[tags[0]], label="This study (free)"), Patch(color=GRAYS[1], label="PRM (Qwen2.5-Math-PRM-7B)")]
    fig.legend(handles=hs, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, "fig_prm")
    FACTS["prm"] = {NAME[t]: load(f"prm__{t}") for t in tags}


# ------------------------------------------------------------------ 14 GraphWord difficulty
def fig_graphword():
    meta = {}
    try:
        for l in gzip.open(os.path.join(DATA, "graphword", "graphword_test.jsonl.gz"), "rt"):
            r = json.loads(l)
            meta[r["question"].strip()] = r
    except Exception:
        return skip("fig_graphword", "no graphword data")
    tags, recs = [], {}
    for t, _, _ in MODELS:
        rows = jsonl(f"math__{t}__graphword")
        if not rows:
            continue
        out = []
        for r in rows:
            mt = meta.get(r["q"].strip())
            if mt is None and isinstance(r.get("id"), str) and r["id"].startswith("gw_test_"):
                p = r["id"].split("_")
                mt = dict(n_ops=int(p[2]), window=None if p[3] == "None" else int(p[3]), n_distract=int(p[4]))
            if mt is not None:
                r = dict(r)
                r["plain"] = bool(fm().correct(fm().parse_answer(r.get("plain_text") or ""), r["gold"]))
                r["ledger"] = bool(fm().correct(fm().parse_answer(r.get("ledger_text") or ""), r["gold"]))
                out.append((mt, r))
        if out:
            tags.append(t)
            recs[t] = out
    if not tags:
        return skip("fig_graphword", "no graphword runs")
    facs = [("n_ops", "Needed operations", [3, 5, 7, 9], str), ("window", "Look-back window", [1, 2, None], lambda v: "any" if v is None else str(v)),
            ("n_distract", "Distractor facts", [0, 2, 4], str)]
    fig, axs = plt.subplots(1, 3, figsize=(W2, 2.2), sharey=True)
    styles = [("ledger", "Ledger", "-", True), ("plain", "Plain CoT", (0, (3, 2)), False)]
    nm = len(tags)
    off = 0.06
    FACTS["graphword"] = {}
    for ax, (key, lab, levels, fmt) in zip(axs, facs):
        for j, t in enumerate(tags):
            for si, (mk, _, ls, filled) in enumerate(styles):
                xs, ys, lo, hi = [], [], [], []
                for li, lv in enumerate(levels):
                    sel = [r for mt, r in recs[t] if mt[key] == lv]
                    if not sel:
                        continue
                    p = sum(bool(r[mk]) for r in sel) / len(sel)
                    c = wilson(p, len(sel))
                    x = li + (j * 2 + si - (2 * nm - 1) / 2) * off
                    xs.append(x); ys.append(p); lo.append(p - c[0]); hi.append(c[1] - p)
                    FACTS["graphword"].setdefault(NAME[t], {}).setdefault(key, {})[f"{fmt(lv)}|{mk}"] = (round(p, 3), len(sel))
                ax.errorbar(xs, ys, yerr=[[max(0, v) for v in lo], [max(0, v) for v in hi]], color=COL[t], ls=ls, marker="o", markersize=4.5, elinewidth=0.7,
                            markerfacecolor=COL[t] if filled else "white", markeredgecolor=COL[t] if not filled else "white",
                            markeredgewidth=0.9 if not filled else 0.6, lw=1.3)
        ax.set_xticks(range(len(levels)))
        ax.set_xticklabels([fmt(v) for v in levels])
        ax.set_xlabel(lab)
        ax.set_ylim(0, 1.03)
    axs[0].set_ylabel("Accuracy (95% Wilson CI)")
    hs = model_handles(tags, line=True) + [Line2D([0], [0], color=INK2, lw=1.3, marker="o", markeredgecolor="white", label="Ledger"),
                                           Line2D([0], [0], color=INK2, lw=1.3, ls=(0, (3, 2)), marker="o", markerfacecolor="white", label="Plain CoT")]
    fig.legend(handles=hs, loc="lower center", ncol=len(hs), bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout(rect=(0, 0.05, 1, 1), w_pad=0.8)
    save(fig, "fig_graphword")
    FACTS["graphword_n"] = {NAME[t]: len(recs[t]) for t in tags}


# ------------------------------------------------------------------ 15 self-training with control
def derived():
    try:
        return json.load(open(os.path.join(HERE, "derived", "derived.json")))
    except Exception:
        return {}


def fig_selftrain():
    ST = derived().get("selftrain") or {}
    q = ST.get("q25_gsm8k_st"); c = ST.get("q25_gsm8k_ctl")
    if not q:
        return skip("fig_selftrain", "no derived selftrain")
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.5), gridspec_kw=dict(width_ratios=[1.35, 1]))
    ax = axs[0]
    groups = [("Qwen2.5-7B\nGSM8K", "Qwen2.5-7B-Instruct", ST.get("q25_gsm8k_st"), ST.get("q25_gsm8k_ctl")),
              ("Qwen2.5-7B\nGSM-Hard", "Qwen2.5-7B-Instruct", ST.get("q25_gsmhard_st"), None),
              ("Qwen3-8B\nGSM8K", "Qwen3-8B", ST.get("q3_8b_gsm8k_st"), None),
              ("Qwen3-8B\nGSM-Hard", "Qwen3-8B", ST.get("q3_8b_gsmhard_st"), None)]
    bw = 0.26
    for i, (lab, t, st, ctl) in enumerate(groups):
        if not st:
            continue
        vals = [(0, st["verified_correct"]["base"], "Base model"),
                (1, ctl["verified_correct"]["new"] if ctl else None, "Control SFT (unfiltered)"),
                (2, st["verified_correct"]["new"], "Checker-filtered SFT")]
        for k, v, _ in vals:
            if v is None:
                continue
            kw = treat(None, {0: 1, 1: 2, 2: 0}[k], COL[t])
            ax.bar(i + (k - 1) * bw, v, bw * 0.9, **kw, zorder=2)
            ax.text(i + (k - 1) * bw, v + 0.012, f"{v:.2f}", ha="center", va="bottom", fontsize=5.6, color=INK2)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([gp[0] for gp in groups])
    ax.set_ylim(0, 0.95)
    ax.tick_params(axis="x", labelsize=6.6)
    ax.set_ylabel("Verified-correct rate (n = 500)")
    ax.set_title("(a) Right answer and every ledger line passes", loc="left")
    ax.legend(handles=treat_handles(["Base model", "Checker-filtered SFT", "Control SFT (unfiltered)"]) if False else
              [Patch(**treat(None, 1, INK2), label="Base model"), Patch(**treat(None, 2, INK2), label="Control SFT (no filter)"),
               Patch(**treat(None, 0, INK2), label="Checker-filtered SFT")], loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=6.5, ncol=3, columnspacing=0.8, handlelength=1.2)
    ax = axs[1]
    rows = [("Qwen2.5 GSM8K: checker $-$ base", "Qwen2.5-7B-Instruct", ST.get("q25_gsm8k_st")),
            ("Qwen2.5 GSM8K: control $-$ base", "Qwen2.5-7B-Instruct", ST.get("q25_gsm8k_ctl")),
            ("Qwen2.5 GSM8K: checker $-$ control", "Qwen2.5-7B-Instruct", ST.get("q25_gsm8k_st_vs_ctl")),
            ("Qwen2.5 GSM-Hard: checker $-$ base", "Qwen2.5-7B-Instruct", ST.get("q25_gsmhard_st")),
            ("Qwen3-8B GSM8K: checker $-$ base", "Qwen3-8B", ST.get("q3_8b_gsm8k_st")),
            ("Qwen3-8B GSM-Hard: checker $-$ base", "Qwen3-8B", ST.get("q3_8b_gsmhard_st"))]
    for i, (lab, t, r) in enumerate(rows):
        if not r:
            continue
        for k, (key, off) in enumerate((("verified_correct", -0.15), ("plain", 0.15))):
            d = r[key]["diff"]; m = d["mean"]; lo, hi = d["ci"]
            ax.errorbar(m, i + off, xerr=[[m - lo], [hi - m]], fmt="o" if k == 0 else "s", color=COL[t], elinewidth=1.0,
                        markerfacecolor=COL[t] if k == 0 else "white", markeredgecolor=COL[t] if k == 1 else "white", zorder=3)
    ax.axvline(0, color=MUTED, lw=0.7)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows], fontsize=6.8)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.grid(True, axis="x"); ax.grid(False, axis="y")
    ax.set_xlabel("Paired difference (95% bootstrap CI)")
    ax.set_title("(b) Verified-correct (circle) and plain accuracy (square)", loc="left")
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig_selftrain")
    FACTS["selftrain"] = {k: (v["verified_correct"] if v and "verified_correct" in v else v) for k, v in ST.items()}


# ------------------------------------------------------------------ 16 rollback hypotheses per model
def fig_rollback_h():
    tags = [t for t, _, _ in MODELS if load(f"rollback__{t}") is not None]
    if not tags:
        return skip("fig_rollback_h", "no rollback")
    RH = derived().get("rollback_hint") or {}
    fig, axs = plt.subplots(1, 3, figsize=(W2, 2.35), gridspec_kw=dict(width_ratios=[1, 1.2, 1.2]))
    ax = axs[0]
    for i, t in enumerate(tags):
        v = load(f"rollback__{t}")["H1_best_line_is_failing_line"]
        ax.bar(i, v, 0.7, color=COL[t], zorder=2)
        ax.text(i, v + 0.015, f"{v:.2f}", ha="center", fontsize=6.5, color=INK2)
    ax.axhline(0.5, color=MUTED, lw=0.7, ls=(0, (3, 2)))
    ax.set_xticks(range(len(tags))); ax.set_xticklabels([NAME[t] for t in tags]); rotate(ax)
    ax.set_ylim(0, 1); ax.set_ylabel("Share of fixable failures")
    ax.set_title("(a) Best line = failing line", loc="left")
    ax = axs[1]
    bw = 0.36
    for i, t in enumerate(tags):
        h = load(f"rollback__{t}")["fix_rate_hint_vs_plain_same_line"]
        ax.bar(i - bw / 2, h["plain"], bw * 0.92, **treat(None, 1, COL[t]), zorder=2)
        ax.bar(i + bw / 2, h["hint"], bw * 0.92, **treat(None, 0, COL[t]), zorder=2)
    ax.set_xticks(range(len(tags))); ax.set_xticklabels([NAME[t] for t in tags]); rotate(ax)
    ax.set_ylim(0, 0.55); ax.set_ylabel("Mean fix rate of a line")
    ax.set_title("(b) Go back without (light) / with hint", loc="left")
    ax = axs[2]
    t2 = [t for t in tags if RH.get(t)]
    for i, t in enumerate(t2):
        r = RH[t]["restart_hint"]; m = r["diff_all_samples"]
        for k, (key, off) in enumerate((("ci_by_failure", -0.13), ("ci_by_problem", 0.13))):
            lo, hi = r[key]
            ax.errorbar(i + off, m, yerr=[[m - lo], [hi - m]], fmt="o" if k == 0 else "s", color=COL[t], elinewidth=1.0,
                        markerfacecolor=COL[t] if k == 0 else "white", markeredgecolor=COL[t] if k == 1 else "white", zorder=3)
        ax.plot(i, r["diff_first_sample"], marker="x", color=INK2, ls="none", zorder=4)
    ax.axhline(0, color=MUTED, lw=0.7)
    ax.set_xticks(range(len(t2))); ax.set_xticklabels([NAME[t] for t in t2]); rotate(ax)
    ax.set_ylabel("Restart + hint $-$ restart")
    ax.set_title("(c) Hinted restart, held-out failures", loc="left")
    hs = [Line2D([0], [0], marker="o", ls="none", color=INK2, label="CI over failures"),
          Line2D([0], [0], marker="s", ls="none", color=INK2, markerfacecolor="white", label="CI over problems"),
          Line2D([0], [0], marker="x", ls="none", color=INK2, label="first sample only")]
    ax.set_ylim(-0.2, 0.45)
    ax.legend(handles=hs, loc="upper left", fontsize=6.0, ncol=1, handletextpad=0.2, borderaxespad=0.2)
    fig.tight_layout(w_pad=0.8)
    save(fig, "fig_rollback_h")
    FACTS["rollback_h"] = {NAME[t]: (load(f"rollback__{t}")["H1_best_line_is_failing_line"], load(f"rollback__{t}")["fix_rate_hint_vs_plain_same_line"]) for t in tags}


# ------------------------------------------------------------------ 17 PRM against the probe, 4 models
def fig_prm4():
    tags = [t for t, _, _ in MODELS if load(f"prm__{t}") is not None and load(f"xmon__{t}") is not None]
    if not tags:
        return skip("fig_prm4", "no prm/xmon")
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.3))
    ax = axs[0]
    for i, t in enumerate(tags):
        pr = load(f"prm__{t}"); sel = g(load(f"xmon__{t}"), "b4_b7", "gsm8k", "y_next", "test", "selected")
        cmb = g(load(f"xmon__{t}"), "b4_b7", "gsm8k", "y_next", "test", "combo")
        if sel is not None:  # Qwen3-8B has no GSM8K hidden states, so it has a PRM score but no probe
            m, (lo, hi) = sel["auc"], sel["ci"]
            ax.errorbar(i - 0.15, m, yerr=[[m - lo], [hi - m]], fmt="o", color=COL[t], elinewidth=1.0, markeredgecolor="white", zorder=3)
        if cmb is not None:
            ax.plot(i, cmb["auc"], marker="^", color=COL[t], markerfacecolor="white", ls="none", zorder=3)
        ax.plot(i + 0.15, pr["y_next"]["prm_step"], marker="s", color=GRAYS[1], ls="none", zorder=3)
    chance(ax)
    ax.set_xticks(range(len(tags))); ax.set_xticklabels([NAME[t] for t in tags])
    ax.set_ylim(0.4, 0.9); ax.set_ylabel("AUROC")
    ax.set_title("(a) A failing line within the next 3 lines", loc="left")
    ax.legend(handles=[Line2D([0], [0], marker="o", ls="none", color=INK2, label="Probe (train-chosen, 95% CI)"),
                       Line2D([0], [0], marker="^", ls="none", color=INK2, markerfacecolor="white", label="Confidence combo"),
                       Line2D([0], [0], marker="s", ls="none", color=GRAYS[1], label="PRM-7B step score")], loc="upper right", fontsize=6.3)
    ax = axs[1]
    bw = 0.36
    for i, t in enumerate(tags):
        c = load(f"prm__{t}")["cot_level_wrong_answer"]
        ax.bar(i - bw / 2, c["checker_flag"], bw * 0.92, color=COL[t], zorder=2)
        ax.bar(i + bw / 2, c["prm_min"], bw * 0.92, color=GRAYS[1], zorder=2)
    chance(ax)
    ax.set_xticks(range(len(tags))); ax.set_xticklabels([NAME[t] for t in tags])
    ax.set_ylim(0.4, 1.1); ax.set_ylabel("AUROC")
    ax.set_title("(b) Wrong answer of a finished ledger", loc="left")
    ax.legend(handles=[Patch(color=INK2, label="Free checker flag (model colour)"), Patch(color=GRAYS[1], label="PRM-7B minimum")], loc="upper center", fontsize=6.3, ncol=2)
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig_prm4")
    FACTS["prm4"] = {NAME[t]: load(f"prm__{t}") for t in tags}


def main():
    for f in (fig_monitor, fig_sweep, fig_early_warning, fig_where_back, fig_repair, fig_gsm_tokens, fig_datasets,
              fig_checker, fig_injection, fig_anatomy, fig_silent, fig_transfer, fig_prm, fig_graphword,
              fig_selftrain, fig_rollback_h, fig_prm4):
        try:
            f()
        except Exception as e:  # keep going so one broken input does not stop the rest
            import traceback
            traceback.print_exc()
            print("FAILED", f.__name__, e)
    json.dump(FACTS, open(os.path.join(OUT, "_facts.json"), "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
