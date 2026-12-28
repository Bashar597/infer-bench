"""Draw the charts from results.csv."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .report import decode_limit, variants
from .results import ResultStore

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
# Colour is the precision, dashes and hatching mean torch.compile. The colours are checked
# for colour blindness.
STYLES = {
    ("hf_eager", "fp32"): ("#257de0", "o", "-", "FP32"),
    ("hf_eager", "fp16"): ("#f47230", "s", "-", "FP16"),
    ("hf_eager", "int8"): ("#00b894", "^", "-", "INT8"),
    ("hf_compiled", "fp16"): ("#f47230", "D", "--", "FP16 + torch.compile"),
}
FALLBACK = (MUTED, "o", ":", None)


def longest_prompt_rows(rows):
    """The rows of each model's own longest prompt, because context sizes differ."""
    longest = {}
    for r in rows:
        longest[r["model"]] = max(r["prompt_length"], longest.get(r["model"], 0))
    return [r for r in rows if r["prompt_length"] == longest[r["model"]]]


def label_position(speed, limit, width, gap):
    """Where a bar's label starts: after the bar, or after the limit line if it would cross it."""
    start = speed + gap
    return limit + gap if start < limit < start + width else start


def _panels(models, width=5.6, height=4.2):
    figure, axes = plt.subplots(1, len(models), figsize=(width * len(models), height), squeeze=False)
    for ax in axes[0]:
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(colors=MUTED, length=0)
        ax.set_axisbelow(True)
    return figure, axes[0]


def _save(figure, title, path):
    figure.suptitle(title, x=0.01, ha="left", color=INK, fontsize=13, fontweight="bold")
    figure.tight_layout()
    figure.savefig(path, dpi=160, facecolor="white")
    plt.close(figure)


def _lines(rows, x, y, title, x_label, y_label, path):
    """One panel per model, one line per variant."""
    models = list(dict.fromkeys(r["model"] for r in rows))
    figure, axes = _panels(models)
    for ax, model in zip(axes, models):
        chosen = [r for r in rows if r["model"] == model]
        for variant in variants(chosen):
            points = sorted(
                (r[x], r[y]) for r in chosen if (r["backend"], r["precision"]) == variant and r[y] is not None
            )
            if not points:
                continue
            color, marker, dash, label = STYLES.get(variant, FALLBACK)
            ax.plot(*zip(*points), color=color, marker=marker, linestyle=dash, markersize=7, linewidth=2,
                    label=label or " ".join(variant), markeredgecolor="white", markeredgewidth=1)
        ticks = sorted({r[x] for r in chosen})
        ax.set_xscale("log", base=2)
        ax.set_xticks(ticks, [str(t) for t in ticks])
        ax.minorticks_off()
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_formatter(lambda value, _: f"{value:,.0f}")
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        name = model.split("/")[-1]
        if x != "prompt_length":
            name += f", {chosen[0]['prompt_length']}-token prompts"
        ax.set_title(name, loc="left", color=INK, fontsize=11)
        ax.set_xlabel(x_label, color=MUTED)
        ax.set_ylabel(y_label, color=MUTED)
    axes[0].legend(facecolor="white", edgecolor="none", framealpha=1, labelcolor=INK)
    _save(figure, title, path)


def _roofline(rows, prompt_length, path):
    """Measured batch-1 decode speed next to the most the memory bandwidth allows."""
    models = list(dict.fromkeys(r["model"] for r in rows))
    figure, axes = _panels(models)
    for ax, model in zip(axes, models):
        chosen = [
            r
            for r in rows
            if r["model"] == model and r["batch_size"] == 1 and r["prompt_length"] == prompt_length and r["decode_tok_s"]
        ]
        limits = [decode_limit(r) for r in chosen]
        for i, (row, limit) in enumerate(zip(chosen, limits)):
            color, _, dash, _ = STYLES.get((row["backend"], row["precision"]), FALLBACK)
            speed = row["decode_tok_s"]
            ax.barh(i, speed, height=0.5, color=color, hatch="///" if dash == "--" else None, edgecolor="white")
            ax.plot([limit, limit], [i - 0.36, i + 0.36], color=INK, linewidth=2.5,
                    label="Memory-bandwidth limit" if i == 0 else None)
            start = label_position(speed, limit, width=max(limits) * 0.17, gap=max(limits) * 0.015)
            ax.text(start, i, f"{speed:.0f} ({speed / limit:.0%})", va="center", color=INK, fontsize=9)
        names = [STYLES.get((r["backend"], r["precision"]), FALLBACK)[3] or r["precision"] for r in chosen]
        ax.set_yticks(range(len(chosen)), names, color=INK)
        ax.set_ylim(len(chosen) - 0.4, -0.6)
        ax.set_xlim(0, max(limits, default=1) * 1.08)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_title(model.split("/")[-1], loc="left", color=INK, fontsize=11)
        ax.set_xlabel("Tokens per second", color=MUTED)
    axes[0].legend(frameon=False, labelcolor=INK, loc="upper center", bbox_to_anchor=(0.5, -0.15))
    _save(figure, "Decode speed at batch size 1, and its limit", path)


def plot_all(out_dir):
    out_dir = Path(out_dir)
    rows = ResultStore(out_dir / "results.csv").rows()
    charts = out_dir / "charts"
    charts.mkdir(parents=True, exist_ok=True)
    short = min(r["prompt_length"] for r in rows)
    short_rows = [r for r in rows if r["prompt_length"] == short]
    single = [r for r in rows if r["batch_size"] == 1]
    _lines(short_rows, "batch_size", "total_tok_s", "Total decode throughput", "Batch size",
           "Tokens per second", charts / "throughput.png")
    _lines(single, "prompt_length", "ttft_p50_ms", "Time to first token at batch size 1",
           "Prompt length (tokens)", "Milliseconds", charts / "ttft.png")
    _lines(longest_prompt_rows(rows), "batch_size", "peak_memory_mb", "Peak GPU memory", "Batch size",
           "MB", charts / "memory.png")
    _roofline(rows, short, charts / "roofline.png")
    print(f"charts written to {charts}")
