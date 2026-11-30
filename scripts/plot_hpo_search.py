#!/usr/bin/env python3
"""Plot a completed HPO run or its published evidence folder; no training imports.

    python scripts/plot_hpo_search.py --study runs/hpo-cpu --output docs/assets/hpo

Requires the visualization extra. Writes SVG, PNG, and an input/output hash
manifest. A completed result and its matching selection lock are mandatory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

BLUE, ORANGE, GREEN, INK = "#0072B2", "#D55E00", "#009E73", "#28323C"
MODEL_NAMES = {
    "transformer": "Transformer",
    "multiscale_residual_mixer": "Multiscale mixer",
    "regime_linear_moe": "Regime linear MoE",
    "deepseek_v41_mini": "DeepSeek mini",
    "glm54_mini": "GLM mini",
    "qwen4_mini": "Qwen mini",
    "timesfm3_mini": "TimesFM mini",
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def finite(value):
    return value is not None and isinstance(value, (int, float)) and math.isfinite(value)


def load_study(study):
    inputs = {}

    def read_json(name):
        path = study / name
        value = json.loads(path.read_text(encoding="utf-8"))
        inputs[name] = sha256(path)
        return value

    result = read_json("result.json")
    if result.get("status") != "completed":
        raise ValueError("Plotting requires a completed result; partial studies are not plotted")
    protocol = read_json("protocol.json")
    lock = read_json("selection_lock.json")
    if result.get("selection_lock_sha256") != inputs["selection_lock.json"]:
        raise ValueError("Result does not match the saved selection lock")
    if lock.get("protocol_sha256") != protocol.get("identity_sha256"):
        raise ValueError("Selection lock does not match the registered protocol")
    if not re.fullmatch(r"[0-9a-f]{64}", protocol.get("identity_sha256", "")):
        raise ValueError("Missing or invalid protocol identity hash")
    selected = result["selected"]
    if selected != lock.get("selected") or lock.get("test_used_for_selection") is not False:
        raise ValueError("Inconsistent or test-selected winner")
    ranking = result["validation_ranking"]
    if ranking != lock.get("ranking"):
        raise ValueError("Result validation ranking differs from the selection lock")
    trials = read_json("trials.json")["trials"]
    numbers = [trial["number"] for trial in trials]
    if len(numbers) != len(set(numbers)) or not trials:
        raise ValueError("Trial numbers must be unique and nonempty")
    confirmation_path = study / "confirmation.csv"
    confirmation = pd.read_csv(confirmation_path)
    inputs["confirmation.csv"] = sha256(confirmation_path)
    columns = {"candidate", "fold", "seed", "rank_ic"}
    if not columns <= set(confirmation) or confirmation[list(columns)].isna().any().any():
        raise ValueError("Confirmation records are incomplete")
    if not np.isfinite(confirmation["rank_ic"]).all():
        raise ValueError("Confirmation Rank IC contains non-finite values")
    expected = {
        (fold["id"], seed)
        for fold in protocol["folds"]
        for seed in protocol["config"]["confirmation_seeds"]
    }
    for candidate in ranking:
        rows = confirmation.loc[confirmation["candidate"] == candidate["candidate"]]
        actual = set(zip(rows["fold"], rows["seed"]))
        if actual != expected or len(rows) != len(expected):
            raise ValueError(f"Incomplete or duplicate confirmation fits: {candidate['candidate']}")
        if not math.isclose(
            rows["rank_ic"].mean(), candidate["mean_validation_rank_ic"], abs_tol=1e-10
        ):
            raise ValueError("Confirmation values disagree with the locked ranking")
    candidates = ["incumbent"] + [
        row["candidate"] for row in ranking if row["candidate"] != "incumbent"
    ][:2]
    if selected not in candidates or "incumbent" not in lock["candidates"]:
        raise ValueError("Selected candidate or incumbent is absent from confirmation evidence")
    daily = None
    interval = result["rank_ic_difference_block_bootstrap"]
    if selected != "incumbent":
        series = []
        for name in (selected, "incumbent"):
            if not re.fullmatch(r"(?:incumbent|trial-\d+)", name):
                raise ValueError("Unsupported candidate identifier")
            relative = f"test-daily-{name}.csv"
            path = study / relative
            frame = pd.read_csv(path, parse_dates=["datetime"]).set_index("datetime")
            if "rank_ic" not in frame or frame.index.has_duplicates or frame.index.hasnans:
                raise ValueError("Daily evaluation records need unique dates and Rank IC")
            series.append(frame["rank_ic"].rename(name))
            inputs[relative] = sha256(path)
        daily = pd.concat(series, axis=1).dropna().sort_index()
        if daily.empty or not np.isfinite(daily.to_numpy()).all():
            raise ValueError("No finite paired historical evaluation dates")
        delta = daily[selected] - daily["incumbent"]
        if interval.get("days") != len(delta):
            raise ValueError("Paired date count differs from the recorded interval")
        if "mean_difference" in interval and not math.isclose(
            delta.mean(), interval["mean_difference"], abs_tol=1e-10
        ):
            raise ValueError("Paired historical values differ from the recorded interval")
        if "lower_95" in interval and not (
            finite(interval["lower_95"])
            and finite(interval["upper_95"])
            and interval["lower_95"] <= interval["upper_95"]
        ):
            raise ValueError("Invalid recorded bootstrap interval")
    return {
        "result": result, "protocol": protocol, "lock": lock, "trials": trials,
        "confirmation": confirmation, "candidates": candidates, "daily": daily,
        "interval": interval, "inputs": inputs,
    }


def style_axis(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#E4E7EB", linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)
    ax.axhline(0, color="#7F8992", linewidth=0.75, zorder=1)


def plot_screening(ax, evidence):
    trials = sorted(evidence["trials"], key=lambda row: row["number"])
    complete, pruned, incumbent = [], [], None
    best_x, best_y, running = [], [], -math.inf
    for trial in trials:
        if trial["state"] == "COMPLETE":
            if not finite(trial["value"]):
                raise ValueError("A completed trial lacks a finite objective")
            complete.append((trial["number"], trial["value"]))
            running = max(running, trial["value"])
            if trial.get("attributes", {}).get("incumbent"):
                incumbent = trial["value"]
        elif trial["state"] == "PRUNED":
            observed = [v for v in trial.get("intermediate_values", {}).values() if finite(v)]
            if observed:
                pruned.append((trial["number"], max(observed)))
        if math.isfinite(running) and trial["state"] in {"COMPLETE", "PRUNED", "FAIL"}:
            best_x.append(trial["number"])
            best_y.append(running)
    if not complete:
        raise ValueError("Completed result has no completed screening trials")
    ax.step(best_x, best_y, where="post", color=GREEN, lw=1.7,
            label="Best completed so far", zorder=2)
    ax.scatter(*zip(*complete), s=37, color=BLUE, label="Complete", zorder=4)
    if pruned:
        ax.scatter(*zip(*pruned), s=40, marker="x", color=ORANGE,
                   label="Pruned: best observed", zorder=4)
    if incumbent is not None:
        ax.axhline(incumbent, color=INK, lw=1.1, ls="--", label="Incumbent screening score")
    ax.set(title="A  Screening on the latest validation fold",
           xlabel="Trial number", ylabel="Mean daily validation Rank IC")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=9))
    ax.legend(loc="best", fontsize=8, frameon=True, framealpha=0.92)
    style_axis(ax)


def candidate_label(name, evidence):
    architecture = evidence["lock"]["candidates"][name]["architecture"]
    label = f"{name}\n{MODEL_NAMES.get(architecture, architecture)}"
    return label + ("\nselected" if name == evidence["result"]["selected"] else "")


def plot_confirmation(ax, evidence):
    frame, names = evidence["confirmation"], evidence["candidates"]
    folds = [fold["id"] for fold in evidence["protocol"]["folds"]]
    colors = [BLUE, ORANGE, GREEN, "#CC79A7", "#8C564B"]
    centers = np.linspace(-0.19, 0.19, len(folds)) if len(folds) > 1 else [0.0]
    for position, name in enumerate(names):
        rows = frame.loc[frame["candidate"] == name]
        for index, fold in enumerate(folds):
            group = rows.loc[rows["fold"] == fold].sort_values("seed")
            jitter = np.linspace(-0.045, 0.045, len(group)) if len(group) > 1 else [0.0]
            ax.scatter(position + centers[index] + np.asarray(jitter), group["rank_ic"],
                       s=35, alpha=0.85, color=colors[index % len(colors)], zorder=3)
        mean = rows["rank_ic"].mean()
        ax.plot([position - 0.28, position + 0.28], [mean, mean], color=INK, lw=2.2,
                zorder=4)
    handles = [Line2D([], [], marker="o", lw=0, color=colors[i % len(colors)], label=fold)
               for i, fold in enumerate(folds)]
    handles.append(Line2D([], [], color=INK, lw=2.2, label="Fold/seed mean"))
    ax.legend(handles=handles, loc="best", fontsize=8, framealpha=0.92)
    labels = [
        candidate_label(name, evidence)
        + f"\nmean {frame.loc[frame['candidate'] == name, 'rank_ic'].mean():+.4f}"
        for name in names
    ]
    ax.set_xticks(range(len(names)), labels)
    ax.set_xlim(-0.6, len(names) - 0.4)
    ax.set(title="B  Confirmation: top two challengers + incumbent",
           ylabel="Mean daily validation Rank IC", xlabel="One point per fold/seed fit")
    ax.tick_params(axis="x", labelsize=9)
    style_axis(ax)


def plot_historical(ax, evidence):
    daily, interval = evidence["daily"], evidence["interval"]
    selected = evidence["result"]["selected"]
    delta = daily[selected] - daily["incumbent"]
    cumulative = delta.expanding().mean()
    ax.plot(daily.index, cumulative, color=BLUE, lw=1.8, label="Cumulative mean paired difference")
    last = daily.index[-1]
    ax.scatter([last], [delta.mean()], marker="D", s=42, color=INK, zorder=5)
    detail = f"{len(delta)} paired dates; final mean {delta.mean():+.4f}"
    if "lower_95" in interval:
        lower, upper = interval["lower_95"], interval["upper_95"]
        ax.vlines(last, lower, upper, color=INK, lw=1.6, zorder=4)
        ax.scatter([last, last], [lower, upper], marker="_", s=95, color=INK, zorder=4)
        detail += f"; recorded exploratory 95% interval [{lower:+.4f}, {upper:+.4f}]"
        ax.legend(handles=[
            Line2D([], [], color=BLUE, lw=1.8, label="Cumulative mean paired difference"),
            Line2D([], [], color=INK, marker="D", lw=1.4,
                   label=f"Final mean / {interval['block_sessions']}-session block interval"),
        ], loc="best", fontsize=8.5, framealpha=0.92)
    else:
        detail += "; no interval: " + interval.get("reason", "not recorded")
        ax.legend(loc="best", fontsize=8.5, framealpha=0.92)
    ax.set_title(f"C  Historical evaluation: {selected} minus incumbent\n{detail}", loc="left")
    ax.set(xlabel="Historical evaluation date", ylabel="Rank IC difference")
    locator = mdates.AutoDateLocator(minticks=4, maxticks=8)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    ax.margins(x=0.04)
    style_axis(ax)


def render(study, output):
    evidence = load_study(study)
    result, protocol = evidence["result"], evidence["protocol"]
    states = Counter(trial["state"] for trial in evidence["trials"])
    has_comparison = evidence["daily"] is not None
    with plt.rc_context({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 10.5,
        "axes.titlelocation": "left", "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK, "ytick.color": INK, "svg.hashsalt": protocol["identity_sha256"],
        "svg.fonttype": "path", "savefig.facecolor": "white",
    }):
        fig = plt.figure(figsize=(14, 10.2 if has_comparison else 7.2), facecolor="white")
        grid = fig.add_gridspec(2 if has_comparison else 1, 2, hspace=0.65, wspace=0.24)
        plot_screening(fig.add_subplot(grid[0, 0]), evidence)
        plot_confirmation(fig.add_subplot(grid[0, 1]), evidence)
        if has_comparison:
            plot_historical(fig.add_subplot(grid[1, :]), evidence)
        counts = "; ".join(f"{count} {state.lower()}" for state, count in sorted(states.items()))
        fig.suptitle("CSI300 neural hyperparameter search", x=0.065, ha="left", fontsize=17,
                     fontweight="bold", y=0.975)
        fig.text(0.065, 0.935 if has_comparison else 0.90,
                 f"{protocol['config']['name']}  |  {counts}", fontsize=9.5)
        footer = (
            "Pruned points show their best observed scores; budgets differ and some reached the final epoch. "
            "Confirmation points are development fits.\n"
            "Historical evaluation is exploratory: prior inspection and model selection are not "
            "adjusted for by the paired interval."
        )
        if not has_comparison:
            footer += " Incumbent retained; no distinct selected challenger."
        fig.text(0.065, 0.075, footer, fontsize=8.3, linespacing=1.5, va="bottom")
        fig.text(0.065, 0.035,
                 f"Completed {result['completed_at_utc']}  |  Protocol SHA256: "
                 f"{protocol['identity_sha256']}", fontsize=7.5)
        fig.subplots_adjust(left=0.065, right=0.97,
                            top=0.88 if has_comparison else 0.82,
                            bottom=0.19 if has_comparison else 0.28)
        output.mkdir(parents=True, exist_ok=True)
        for suffix in ("svg", "png"):
            kwargs = {"dpi": 180} if suffix == "png" else {
                "metadata": {"Date": None, "Creator": "plot_hpo_search.py",
                             "Description": footer}
            }
            fig.savefig(output / f"hpo-search.{suffix}", **kwargs)
        plt.close(fig)
    manifest = {
        "protocol_sha256": protocol["identity_sha256"],
        "completed_at_utc": result["completed_at_utc"], "selected": result["selected"],
        "plotted_confirmation_candidates": evidence["candidates"],
        "trial_states": dict(states), "inputs": evidence["inputs"],
        "script_sha256": sha256(Path(__file__)),
        "outputs": {name: sha256(output / name) for name in ("hpo-search.svg", "hpo-search.png")},
        "interpretation": footer,
    }
    (output / "hpo-search-manifest.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True, help="Completed study/evidence directory")
    parser.add_argument("--output", type=Path, required=True, help="SVG/PNG output directory")
    args = parser.parse_args()
    try:
        manifest = render(args.study.resolve(), args.output.resolve())
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    print(json.dumps({"output": str(args.output), "selected": manifest["selected"]}))


if __name__ == "__main__":
    main()
