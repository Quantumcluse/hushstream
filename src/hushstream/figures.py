"""Static figures and tables for the documentation, drawn from the cached results."""

from __future__ import annotations

import csv
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from .corpus import SENSITIVE, Answer
from .experiments import CLASSES, MAIN_ATTACKERS, cost
from .observe import simulated_view
from .report import DEFAULT_BUDGET, group, mean
from .shaper import PROFILES, Profile

INK, QUIET, GRID, SURFACE = "#191919", "#666666", "#e3e3e3", "#ffffff"
BLUE, ORANGE = "#257de0", "#f47230"
BLUES = ("#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1757ac", "#0e3d7e")
TITLES = {
    "open": "Plain TLS",
    "batch": "Batches of 8 tokens",
    "random": "Random padding",
    "bucket": "32-byte buckets",
    "uniform": "Uniform frames",
    "hush": "Hush (fixed rate)",
}


def strongest(main: dict[tuple, list[dict]], profile: str) -> tuple[str, list[dict]]:
    """The attacker with the highest mean accuracy against a profile."""
    name = max(MAIN_ATTACKERS, key=lambda a: mean(main[(profile, a)], "accuracy"))
    return name, main[(profile, name)]


def _axes(width: float, height: float, columns: int = 1, **options):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": ["Segoe UI", "DejaVu Sans"],
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": QUIET,
            "xtick.color": QUIET,
            "ytick.color": INK,
            "axes.edgecolor": GRID,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
        }
    )
    figure, axes = plt.subplots(1, columns, figsize=(width, height), dpi=200, **options)
    for axis in np.atleast_1d(axes):
        axis.spines[["top", "right"]].set_visible(False)
        axis.set_axisbelow(True)
        axis.tick_params(length=0)
    return figure, axes


def _save(figure, path: Path) -> None:
    import matplotlib.pyplot as plt

    figure.savefig(path, facecolor=SURFACE, bbox_inches="tight", metadata={"Software": None})
    plt.close(figure)


def leakage_chart(main, path: Path) -> None:
    figure, axis = _axes(7.2, 3.3)
    names = list(PROFILES)[::-1]
    for i, name in enumerate(names):
        _, runs = strongest(main, name)
        value = 100 * mean(runs, "accuracy")
        low, high = 100 * mean(runs, "accuracy_low"), 100 * mean(runs, "accuracy_high")
        axis.barh(i, value, height=0.5, color=BLUE)
        axis.plot([low, high], [i, i], color=INK, linewidth=1.2)
        box = {"facecolor": SURFACE, "edgecolor": "none", "pad": 1.5}
        axis.text(high + 1, i, f"{value:.1f}%", va="center", bbox=box, zorder=4)
    chance = 100 / len(CLASSES)
    limit = 100 * (DEFAULT_BUDGET * (1 - 1 / len(CLASSES)) + 1 / len(CLASSES))
    for x, text, side in ((chance, "guessing", "right"), (limit, "budget", "left")):
        axis.axvline(x, color=QUIET, linewidth=1.5, linestyle=(0, (4, 2.7)))
        shift = -0.6 if side == "right" else 0.6
        axis.text(
            x + shift, len(names) - 0.42, f"{text} {x:.1f}%", color=QUIET, ha=side, fontsize=9
        )
    axis.set_yticks(range(len(names)), [TITLES[n] for n in names])
    axis.set_ylim(-0.6, len(names) - 0.1)
    axis.set_xlabel("Topic accuracy of the strongest retrained attacker (8 topics, balanced)")
    axis.grid(axis="x", color=GRID, linewidth=0.8)
    axis.xaxis.set_major_formatter("{x:.0f}%")
    _save(figure, path)


def wire_chart(answer: Answer, path: Path) -> None:
    figure, axes = _axes(7.2, 2.5, 2, sharey=True)
    for axis, name in zip(axes, ("open", "hush"), strict=True):
        view = simulated_view(answer, PROFILES[name])
        axis.vlines(view.times, 0, view.sizes, color=BLUE, linewidth=0.7)
        axis.set_title(TITLES[name])
        axis.set_xlabel("Seconds since the request")
        axis.set_ylim(0, 1.08 * simulated_view(answer, PROFILES["hush"]).sizes.max())
        axis.grid(axis="y", color=GRID, linewidth=0.8)
    axes[0].set_ylabel("TLS record (bytes)")
    axes[0].tick_params(axis="y", labelcolor=QUIET)
    figure.tight_layout()
    _save(figure, path)


def adaptive_chart(main, naive, path: Path) -> None:
    figure, axis = _axes(7.2, 3.4)
    names = [n for n in PROFILES if n != "open"][::-1]
    for i, name in enumerate(names):
        fixed = 100 * max(mean(naive[(name, a)], "accuracy") for a in ("ngram", "lightgbm"))
        adaptive = 100 * max(mean(main[(name, a)], "accuracy") for a in ("ngram", "lightgbm"))
        for offset, value, color in ((0.17, fixed, ORANGE), (-0.17, adaptive, BLUE)):
            axis.barh(i + offset, value, height=0.3, color=color)
            axis.text(value + 0.5, i + offset, f"{value:.1f}%", va="center", fontsize=9)
    axis.axvline(100 / len(CLASSES), color=QUIET, linewidth=1.5, linestyle=(0, (4, 2.7)))
    axis.text(
        100 / len(CLASSES) + 0.4, len(names) - 0.42, "guessing 12.5%", color=QUIET, fontsize=9
    )
    axis.set_yticks(range(len(names)), [TITLES[n] for n in names])
    axis.set_ylim(-0.6, len(names) - 0.1)
    axis.xaxis.set_major_formatter("{x:.0f}%")
    axis.grid(axis="x", color=GRID, linewidth=0.8)
    axis.set_xlabel("Topic accuracy (stronger of n-gram and LightGBM)")
    handles = [axis.barh(0, 0, color=c) for c in (ORANGE, BLUE)]
    axis.legend(
        handles, ["Trained on plain TLS", "Retrained on the defence"], frameon=False,
        loc="lower right",
    )  # fmt: skip
    _save(figure, path)


def confusion_chart(runs: Sequence[dict], path: Path) -> None:
    from matplotlib.colors import LinearSegmentedColormap

    figure, axis = _axes(5.6, 4.8)
    table = np.sum([r["confusion"] for r in runs], axis=0).astype(float)
    share = 100 * table / table.sum(1, keepdims=True)
    axis.imshow(share, cmap=LinearSegmentedColormap.from_list("b", BLUES), vmin=0, vmax=100)
    for (row, column), value in np.ndenumerate(share):
        color = "white" if value > 50 else INK
        axis.text(column, row, f"{value:.0f}", ha="center", va="center", color=color, fontsize=9)
    axis.set_xticks(range(len(CLASSES)), CLASSES, rotation=40, ha="right")
    axis.set_yticks(range(len(CLASSES)), CLASSES)
    axis.set_xlabel("Guessed topic")
    axis.set_ylabel("Real topic (% of its answers)")
    axis.spines[:].set_visible(False)
    _save(figure, path)


def tables(main, naive, control, features, steps, fresh, answers, folder: Path) -> dict:
    """Write results.json and the main CSV; return the summary."""
    fields = (
        "accuracy", "accuracy_low", "accuracy_high", "advantage", "advantage_upper",
        "sensitive_ap", "precision_1pct_recall10",
    )  # fmt: skip

    def collect(table):
        return {
            "/".join(str(k) for k in key): {f: round(mean(runs, f), 4) for f in fields}
            | {
                "accuracy_sd": round(float(np.std([r["accuracy"] for r in runs])), 4),
                "runs": len(runs),
            }
            for key, runs in table.items()
        }

    step_costs = {}
    for name in {key[0] for key in steps}:
        step = int(name.rsplit("-", 1)[1])
        profile = Profile(**{**vars(PROFILES["hush"]), "name": name, "length_step": step})
        step_costs[name] = {k: round(v, 3) for k, v in cost(answers, profile).items()}
    summary = {
        "main": collect(main),
        "naive": collect(naive),
        "control": collect(control),
        "features": collect(features),
        "length_step": collect(steps),
        "fresh": collect(fresh),
        "length_step_cost": step_costs,
        "cost": {
            n: {k: round(v, 3) for k, v in cost(answers, p).items()} for n, p in PROFILES.items()
        },
        "count_bound": {n: round(mean(main[(n, "length")], "count_bound"), 4) for n in PROFILES},
        "count_bound_steps": {
            k[0]: round(mean(v, "count_bound"), 4) for k, v in steps.items() if k[1] == "length"
        },
        "sensitive_base": round(mean(main[("open", "length")], "sensitive_base"), 4),
        "sensitive_topics": list(SENSITIVE),
        "strongest": {n: strongest(main, n)[0] for n in PROFILES},
    }
    (folder / "results.json").write_text(
        json.dumps(summary, indent=2) + "\n", "utf-8", newline="\n"
    )
    with (folder / "main.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["profile", "attacker", *fields, "accuracy_sd", "runs"])
        for key, row in summary["main"].items():
            writer.writerow([*key.split("/"), *row.values()])
    return summary


def build(results: dict[str, list[dict]], answers: Sequence[Answer], folder: Path) -> dict:
    folder.mkdir(parents=True, exist_ok=True)
    main = group(results["main"], "profile", "attacker")
    naive = group(results["naive"], "profile", "attacker")
    leakage_chart(main, folder / "leakage.png")
    adaptive_chart(main, naive, folder / "adaptive.png")
    confusion_chart(strongest(main, "open")[1], folder / "confusion.png")
    typical = sorted(answers, key=lambda a: (len(a.chunks), a.id))[len(answers) // 2]
    wire_chart(typical, folder / "wire.png")
    return tables(
        main,
        naive,
        group(results["control"], "attacker"),
        group(results["features"], "profile", "keep", "attacker"),
        group(results["length_step"], "profile", "attacker"),
        group(results["fresh"], "profile", "attacker"),
        answers,
        folder,
    )
