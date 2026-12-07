"""Read a finished training run from its saved records and say whether the reward changed over the batches.

    python scripts/analyze_run.py <run folder> [--out <folder outside git>]

No sampling and no Tinker call: everything comes from run.json and batch_NNNNNN/group_*.json. The rule below was
fixed on 2026-12-05, before the 30-batch run it was written for. The script applies it and adjusts nothing.

- Primary: the slope of attempt reward on batch number, by least squares over all valid attempts, using the reward
  the run trained on. Standard errors are clustered by batch. Verdict "improved" if the 95% interval of the slope
  is above 0, otherwise "no detectable change".
- Secondary: mean reward of the last 5 batches minus the first 5, with a 95% bootstrap interval.
- Both again under the other partial-credit rule, beside them. Only the primary under the trained reward decides.

Where the rule leaves a detail open, this is what the script does (decided before any result was computed):
- clustered standard errors with the usual small-sample factor G/(G-1) x (N-1)/(N-2), and the interval from
  Student's t with G-1 degrees of freedom (G = number of batches);
- the bootstrap draws whole batches with replacement inside each of the two periods (the same clustering as the
  primary), 10,000 draws, seed 0, percentile interval.

Also reported, with no threshold: per batch the mean reward under each rule, the pass rate, turns to submit, the
loop's entropy, the cost and whether the batch trained; for the whole run the rebuild check's outcomes and every
count of the shortcut log; every attempt with reward 0 or below. A plot of batch mean and pass rate is saved as SVG.
Output: <out>/analysis.json, analysis.md and plot.svg (default <run folder>/analysis).

A figure of several runs on one chart, instead of the analysis:

    python scripts/analyze_run.py <run folder> --compare <run folder> [...] --figure <file.png>

It draws the mean reward of each batch under the cell rule against the batch number, one line per run, labelled
"Run 1", "Run 2" in the order given, with the reward axis from 0 to 1. It writes the PNG and prints the numbers it
drew, and nothing else: no analysis file is written. The picture holds batch means only, so it may be saved inside
the repository. It needs matplotlib (requirements-tinker.txt).
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from elt_rlvr.episode import REBUILD_OUTCOMES  # noqa: E402

RULES = ("cell_rule", "column_rule")
NAMES = {"cell_rule": "cell rule", "column_rule": "column rule"}
LEVEL = 0.95
PERIOD = 5  # batches in "the first" and "the last"
DRAWS, SEED = 10_000, 0
IMPROVED, NO_CHANGE = "improved", "no detectable change"
NOT_RUN = "not run"


# ---- reading


def load(run: Path) -> tuple[dict, list[dict], list[dict]]:
    """run.json, one row per valid attempt, one row per batch."""
    record = json.loads((run / "run.json").read_text())
    trained_rule = "cell_rule" if (record.get("reward_settings") or {}).get("cell_credit") else "column_rule"
    attempts, batches = [], []
    for folder in sorted(run.glob("batch_[0-9]*")):
        if not (folder / "batch.json").is_file():
            continue
        batch = json.loads((folder / "batch.json").read_text())
        mine = []
        for path in sorted(folder.glob("group_*.json")):
            group = json.loads(path.read_text())
            for a in group["attempts"]:
                report = a["report"]
                by_rule = report["reward_by_rule"]
                if abs(by_rule[trained_rule] - a["reward"]) > 1e-9:
                    raise SystemExit(f"{a['attempt_id']}: trained on {a['reward']}, but its report says "
                                     f"{by_rule[trained_rule]} under the {NAMES[trained_rule]}")
                tables = report["tables"]
                mine.append({
                    "batch": batch["batch"], "group": group["group"], "index": a["index"], "attempt": a["attempt_id"],
                    "reward": a["reward"], **{rule: by_rule[rule] for rule in RULES},
                    "passed": not report.get("gated") and all(t.get("match") for t in tables.values()),
                    "turns": a["turns"], "stop_reason": a["stop_reason"], "submitted": bool(a["submitted"]),
                    "context_overflow": bool(report.get("context_overflow")),
                    "rebuild": (report.get("rebuild") or {}).get("status") or NOT_RUN,
                    "audit": report.get("audit") or {}, "flags": report.get("flags") or [],
                    "gates": [name for name, found in (report.get("gate") or {}).items() if found],
                    "extra_tables": report.get("extra_tables") or [],
                    "reply_errors": report.get("reply_errors") or {},
                    "tables": {name: table_state(t) for name, t in tables.items()},
                })
        attempts += mine
        metrics = batch.get("training_metrics") or {}
        submitted = [a["turns"] for a in mine if a["submitted"]]
        batches.append({
            "batch": batch["batch"], "status": batch["status"], "trained": batch["status"] == "trained",
            "valid": len(mine), "invalid": sum(batch.get("invalid_attempts") or []),
            **{rule: mean([a[rule] for a in mine]) for rule in RULES},
            "pass_rate": mean([float(a["passed"]) for a in mine]),
            "submitted": len(submitted), "turns_to_submit": mean(submitted),
            "entropy": metrics.get("optim/entropy") if batch["status"] == "trained" else None,
            "cost": batch.get("cost_at_list_price"),
        })
    return {**record, "trained_rule": trained_rule}, attempts, batches


def table_state(t: dict) -> str:
    if t.get("status") != "ok":
        return str(t.get("status"))
    if t.get("match"):
        return "matches"
    if t.get("rows_got") != t.get("rows_expected"):
        return f"{t.get('rows_got')} rows, {t.get('rows_expected')} expected"
    return f"{t.get('creditable_matched')} of {t.get('creditable')} creditable columns match"


def mean(values: list[float]) -> float | None:
    return float(np.mean(values)) if values else None


# ---- the rule


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction of the incomplete beta function (Lentz's method)."""
    tiny = 1e-300
    c, d = 1.0, 1.0 - (a + b) * x / (a + 1.0)
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 500):
        for numerator in (m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m)),
                          -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))):
            d = 1.0 + numerator * d
            d = 1.0 / (d if abs(d) > tiny else tiny)
            c = 1.0 + numerator / c
            c = c if abs(c) > tiny else tiny
            h *= d * c
        if abs(d * c - 1.0) < 1e-15:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    if x <= 0.0 or x >= 1.0:
        return 0.0 if x <= 0.0 else 1.0
    front = math.exp(a * math.log(x) + b * math.log(1.0 - x) + math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b))
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def t_cdf(t: float, df: float) -> float:
    tail = 0.5 * _betainc(df / 2.0, 0.5, df / (df + t * t))
    return 1.0 - tail if t > 0 else tail


def t_quantile(p: float, df: float) -> float:
    """Student's t quantile for p above 0.5, by bisection (no scipy in the environment)."""
    low, high = 0.0, 1e4
    for _ in range(200):
        middle = (low + high) / 2.0
        low, high = (middle, high) if t_cdf(middle, df) < p else (low, middle)
    return (low + high) / 2.0


def slope(y: list[float], x: list[float], cluster: list) -> dict:
    """Least squares of y on x with an intercept; the slope's standard error clustered by `cluster`."""
    y, x = np.asarray(y, float), np.asarray(x, float)
    design = np.column_stack([np.ones(len(x)), x])
    bread = np.linalg.inv(design.T @ design)
    beta = bread @ design.T @ y
    residual = y - design @ beta
    names = sorted(set(cluster))
    cluster = np.asarray(cluster)
    meat = np.zeros((2, 2))
    for name in names:
        rows = cluster == name
        score = design[rows].T @ residual[rows]
        meat += np.outer(score, score)
    n, k, g = len(y), 2, len(names)
    if g < 3:
        raise SystemExit(f"{g} batches: too few for a clustered standard error")
    variance = bread @ meat @ bread * (g / (g - 1)) * ((n - 1) / (n - k))
    se = float(math.sqrt(variance[1, 1]))
    t = t_quantile(0.5 + LEVEL / 2, g - 1)
    low, high = float(beta[1] - t * se), float(beta[1] + t * se)
    return {"slope_per_batch": float(beta[1]), "intercept": float(beta[0]), "se_clustered": se, "t_quantile": t,
            "degrees_of_freedom": g - 1, "low": low, "high": high, "attempts": n, "batches": g,
            "verdict": IMPROVED if low > 0 else NO_CHANGE}


def first_against_last(attempts: list[dict], key: str) -> dict | None:
    """Mean of the last PERIOD batches minus the first PERIOD, bootstrap by whole batches inside each period."""
    by_batch = collections.defaultdict(list)
    for a in attempts:
        by_batch[a["batch"]].append(a[key])
    order = sorted(by_batch)
    if len(order) < 2 * PERIOD:
        return None
    first, last = order[:PERIOD], order[-PERIOD:]
    pooled = lambda names: float(np.mean([v for name in names for v in by_batch[name]]))  # noqa: E731
    rng = np.random.default_rng(SEED)
    draws = np.empty(DRAWS)
    for i in range(DRAWS):
        draws[i] = pooled(rng.choice(last, size=PERIOD)) - pooled(rng.choice(first, size=PERIOD))
    low, high = (float(v) for v in np.percentile(draws, [100 * (1 - LEVEL) / 2, 100 * (1 + LEVEL) / 2]))
    return {"first_batches": first, "last_batches": last, "first_mean": pooled(first), "last_mean": pooled(last),
            "difference": pooled(last) - pooled(first), "low": low, "high": high, "draws": DRAWS, "seed": SEED}


def analyze(record: dict, attempts: list[dict], batches: list[dict]) -> dict:
    trained = record["trained_rule"]
    by_rule = {}
    for rule in RULES:
        by_rule[rule] = {"trained_on": rule == trained,
                         "primary": slope([a[rule] for a in attempts], [a["batch"] for a in attempts],
                                          [a["batch"] for a in attempts]),
                         "secondary": first_against_last(attempts, rule)}
    rebuild = collections.Counter(a["rebuild"] for a in attempts)
    shortcut = collections.defaultdict(lambda: {"total": 0, "attempts_above_0": 0})
    for a in attempts:
        for part, counts in a["audit"].items():
            for name, value in (counts or {}).items():
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    shortcut[f"{part}.{name}"]["total"] += value
                    shortcut[f"{part}.{name}"]["attempts_above_0"] += value > 0
    other = {"gated": collections.Counter(g for a in attempts for g in a["gates"]),
             "flags": collections.Counter(f for a in attempts for f in a["flags"]),
             "attempts_with_tables_beside_the_targets": sum(bool(a["extra_tables"]) for a in attempts),
             "context_overflow": sum(a["context_overflow"] for a in attempts),
             "stop_reasons": collections.Counter(a["stop_reason"] for a in attempts),
             "reply_errors": dict(sum((collections.Counter(a["reply_errors"]) for a in attempts), collections.Counter()))}
    zeros = [a for a in attempts if a["reward"] <= 0]
    order = sorted(b["batch"] for b in batches)
    early, late = set(order[:10]), set(order[-10:])
    return {
        "run": record.get("out"), "task": record.get("task"), "trained_rule": trained,
        "verdict": by_rule[trained]["primary"]["verdict"], "by_rule": by_rule, "batches": batches,
        "valid_attempts": len(attempts), "invalid_attempts": record.get("invalid_attempts"),
        "rebuild": {name: rebuild.get(name, 0) for name in (*REBUILD_OUTCOMES, NOT_RUN)},
        "shortcut_log": dict(shortcut), "other_counts": other,
        "zeros": [{k: a[k] for k in ("batch", "index", "attempt", "reward", "stop_reason", "turns", "submitted",
                                     "tables", "extra_tables")} for a in zeros],
        # a context overflow with nothing built scores below 0 (the penalty): counted apart from the exact zeros
        "zeros_count": {"exactly_0": {"all": sum(a["reward"] == 0 for a in zeros),
                                      "first_10_batches": sum(a["batch"] in early and a["reward"] == 0 for a in zeros),
                                      "last_10_batches": sum(a["batch"] in late and a["reward"] == 0 for a in zeros)},
                        "below_0": {"all": sum(a["reward"] < 0 for a in zeros),
                                    "first_10_batches": sum(a["batch"] in early and a["reward"] < 0 for a in zeros),
                                    "last_10_batches": sum(a["batch"] in late and a["reward"] < 0 for a in zeros)}},
    }


# ---- output


def number(value, digits: int = 3) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def verdict_line(result: dict) -> str:
    p = result["by_rule"][result["trained_rule"]]["primary"]
    return (f"VERDICT: {result['verdict']}. Slope {p['slope_per_batch']:+.4f} reward per batch, 95% interval "
            f"{p['low']:+.4f} to {p['high']:+.4f} ({NAMES[result['trained_rule']]}, {p['attempts']} attempts, "
            f"{p['batches']} batches, standard error clustered by batch).")


def text(result: dict) -> str:
    lines = [verdict_line(result), "", f"Run: {result['run']} (task {result['task']}). Valid attempts "
             f"{result['valid_attempts']}, invalid {result['invalid_attempts']}.", "",
             "| rule | slope per batch | clustered SE | 95% interval | verdict | first 5 mean | last 5 mean | "
             "last minus first | 95% bootstrap interval |", "|---|---|---|---|---|---|---|---|---|"]
    for rule in RULES:
        r = result["by_rule"][rule]
        p, s = r["primary"], r["secondary"]
        second = (f"{s['first_mean']:.3f} | {s['last_mean']:.3f} | {s['difference']:+.3f} | {s['low']:+.3f} to "
                  f"{s['high']:+.3f}") if s else "- | - | - | fewer than 10 batches"
        lines.append(f"| {NAMES[rule]}{' (trained on)' if r['trained_on'] else ''} | {p['slope_per_batch']:+.4f} | "
                     f"{p['se_clustered']:.4f} | {p['low']:+.4f} to {p['high']:+.4f} | {p['verdict']} | {second} |")
    p = result["by_rule"][result["trained_rule"]]["primary"]
    lines += ["", f"Interval: slope plus or minus {p['t_quantile']:.3f} standard errors (Student's t, "
              f"{p['degrees_of_freedom']} degrees of freedom). Bootstrap: whole batches drawn inside each period, "
              f"{DRAWS} draws, seed {SEED}. Only the first row's verdict decides.", "",
              "| batch | trained | mean, cell rule | mean, column rule | pass rate | submitted | turns to submit | "
              "entropy | cost |", "|---|---|---|---|---|---|---|---|---|"]
    for b in result["batches"]:
        lines.append(f"| {b['batch']} | {'yes' if b['trained'] else 'no: ' + b['status']} | {number(b['cell_rule'])} | "
                     f"{number(b['column_rule'])} | {number(b['pass_rate'])} | {b['submitted']} of {b['valid']} | "
                     f"{number(b['turns_to_submit'], 1)} | {number(b['entropy'])} | ${number(b['cost'], 2)} |")
    lines += ["", "Pass: every target table matches in full. Turns to submit: mean over the attempts that submitted. "
              "Entropy: the loop's optim/entropy, minus the mean log-probability of the sampled tokens, trained "
              "batches only. Cost: at list price.", "", "Rebuild check, whole run: "
              + ", ".join(f"{name} {count}" for name, count in result["rebuild"].items()) + ".", "",
              "| shortcut log count | total | attempts above 0 |", "|---|---|---|"]
    for name, counts in sorted(result["shortcut_log"].items()):
        lines.append(f"| {name} | {counts['total']} | {counts['attempts_above_0']} |")
    other = result["other_counts"]
    lines += ["", f"Gates fired: {dict(other['gated']) or 'none'}. Flags: {dict(other['flags']) or 'none'}. Attempts "
              f"that left tables beside the targets: {other['attempts_with_tables_beside_the_targets']}. Context "
              f"overflow: {other['context_overflow']}. Stop reasons: {dict(other['stop_reasons'])}. Reply errors: "
              f"{other['reply_errors']}.", "",
              "Attempts with reward 0 or below: " + "; ".join(
                  f"{name.replace('_', ' ')}: {c['all']} (first 10 batches {c['first_10_batches']}, last 10 batches "
                  f"{c['last_10_batches']})" for name, c in result["zeros_count"].items()) + ".", "",
              "| batch | attempt | reward | stop reason | turns | target tables | tables left elsewhere |",
              "|---|---|---|---|---|---|---|"]
    for z in result["zeros"]:
        tables = "; ".join(f"{name}: {state}" for name, state in z["tables"].items())
        lines.append(f"| {z['batch']} | {z['attempt']} | {z['reward']:g} | {z['stop_reason']} | {z['turns']} | {tables} | "
                     f"{', '.join(z['extra_tables']) or '-'} |")
    return "\n".join(lines)


def plot(result: dict) -> str:
    """Batch mean (trained reward) and pass rate against batch number, as SVG (no plotting library needed)."""
    batches, trained = result["batches"], result["trained_rule"]
    width, height, left, right, top, bottom = 900, 460, 60, 20, 40, 50
    last = max(b["batch"] for b in batches) or 1
    x = lambda batch: left + (width - left - right) * batch / last  # noqa: E731
    y = lambda value: top + (height - top - bottom) * (1 - value)  # noqa: E731
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" font-family="sans-serif" '
           f'font-size="12">', f'<rect width="{width}" height="{height}" fill="white"/>',
           f'<text x="{left}" y="22" font-size="14">{result["task"]}: batch mean reward ({NAMES[trained]}) and pass '
           f'rate by batch</text>']
    for tick in (0, 0.25, 0.5, 0.75, 1):
        out.append(f'<line x1="{left}" x2="{width - right}" y1="{y(tick):.1f}" y2="{y(tick):.1f}" stroke="#ddd"/>')
        out.append(f'<text x="{left - 8}" y="{y(tick) + 4:.1f}" text-anchor="end">{tick}</text>')
    for b in batches:
        if b["batch"] % 5 == 0 or b["batch"] == last:
            out.append(f'<text x="{x(b["batch"]):.1f}" y="{height - bottom + 18}" text-anchor="middle">{b["batch"]}</text>')
    out.append(f'<text x="{(left + width - right) / 2}" y="{height - 10}" text-anchor="middle">batch number</text>')
    p = result["by_rule"][trained]["primary"]
    fit = [(b, min(1, max(0, p["intercept"] + p["slope_per_batch"] * b))) for b in (0, last)]
    out.append(f'<line x1="{x(fit[0][0]):.1f}" y1="{y(fit[0][1]):.1f}" x2="{x(fit[1][0]):.1f}" y2="{y(fit[1][1]):.1f}" '
               f'stroke="#1f77b4" stroke-dasharray="6 4" opacity="0.6"/>')
    for key, colour, label in ((trained, "#1f77b4", "batch mean reward"), ("pass_rate", "#d95f02", "pass rate")):
        points = " ".join(f"{x(b['batch']):.1f},{y(b[key]):.1f}" for b in batches)
        out.append(f'<polyline points="{points}" fill="none" stroke="{colour}" stroke-width="2"/>')
        for b in batches:
            out.append(f'<circle cx="{x(b["batch"]):.1f}" cy="{y(b[key]):.1f}" r="3.5" stroke="{colour}" '
                       f'fill="{colour if b["trained"] else "white"}"/>')
        row = 0 if key == trained else 1
        out.append(f'<line x1="{left + 20}" x2="{left + 50}" y1="{top + 12 + 18 * row}" y2="{top + 12 + 18 * row}" '
                   f'stroke="{colour}" stroke-width="2"/>')
        out.append(f'<text x="{left + 56}" y="{top + 16 + 18 * row}">{label}</text>')
    out.append(f'<text x="{left + 56}" y="{top + 52}">dashed: fitted line; hollow point: batch not trained</text>')
    out.append("</svg>")
    return "\n".join(out)


# ---- several runs on one chart

FIGURE_RULE = "cell_rule"
# one colour per run, in this order (blue, orange, aqua, yellow: told apart with the common colour-vision
# deficiencies when neighbours); the inks of the text and the grid
RUN_COLOURS = ("#257de0", "#f47230", "#00b894", "#f2a600")
INK, QUIET, GRID = "#191919", "#666666", "#e6e6e6"


def figure_series(runs: list[Path]) -> list[dict]:
    """Per run, in the order given: its label, its task, and the mean reward of each batch under FIGURE_RULE."""
    if len(runs) > len(RUN_COLOURS):
        raise SystemExit(f"{len(runs)} runs: the figure takes at most {len(RUN_COLOURS)}")
    series = []
    for number_, run in enumerate(runs, start=1):
        record, attempts, batches = load(run)
        points = [(b["batch"], b[FIGURE_RULE]) for b in batches if b[FIGURE_RULE] is not None]
        if not points:
            raise SystemExit(f"no valid attempt found under {run}")
        series.append({"label": f"Run {number_}", "task": record.get("task"), "attempts": len(attempts),
                       "batch": [b for b, _ in points], "mean_reward": [m for _, m in points]})
    return series


def figure(series: list[dict]):
    """Mean reward per batch against batch number, one line per run, the reward axis from 0 to 1."""
    from matplotlib.figure import Figure  # only this option needs matplotlib

    # short and wide, with text large enough to stay readable when the figure is placed at page width in a document
    fig = Figure(figsize=(6.5, 2.6), dpi=200, facecolor="white")
    text, title = 13.5, 16.5
    ax = fig.add_subplot()
    last = max(max(s["batch"]) for s in series)
    ends = sorted(s["mean_reward"][-1] for s in series)
    # the label again at each line's end, so runs are not told apart by colour alone; left to the legend when two
    # lines end too close for their labels to stand apart
    end_labels = all(b - a >= 0.05 for a, b in zip(ends, ends[1:]))
    for s, colour in zip(series, RUN_COLOURS):
        ax.plot(s["batch"], s["mean_reward"], label=s["label"], color=colour, linewidth=2, marker="o", markersize=5.5,
                markeredgecolor="white", markeredgewidth=1, solid_capstyle="round", solid_joinstyle="round",
                clip_on=False, zorder=3)
        if end_labels:
            ax.annotate(s["label"], (s["batch"][-1], s["mean_reward"][-1]), xytext=(7, 0), textcoords="offset points",
                        va="center", color=INK, fontsize=text, annotation_clip=False)
    ax.set_ylim(0, 1)
    ax.set_xlim(-0.5, last + 0.5)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xticks(sorted({*range(0, last + 1, 5), last}))
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=QUIET, length=0, labelsize=text)
    ax.set_xlabel("batch number", color=QUIET, fontsize=text)
    ax.set_ylabel(f"mean reward\n({NAMES[FIGURE_RULE]})", color=QUIET, fontsize=text)
    tasks = ", ".join(sorted({str(s["task"]) for s in series}))
    ax.set_title(f"{tasks}: mean reward per batch", loc="left", color=INK, fontsize=title, pad=9)
    # lower right: late batches score high, so that corner is free of points
    ax.legend(loc="lower right", frameon=False, fontsize=text, labelcolor=INK, ncols=len(series), borderaxespad=0.2,
              handlelength=1.6, columnspacing=1.2)
    fig.subplots_adjust(left=0.155, right=0.895, top=0.845, bottom=0.235)
    return fig


def figure_text(series: list[dict]) -> str:
    """The numbers of the figure as a table: one row per batch, one column per run."""
    by_run = [dict(zip(s["batch"], s["mean_reward"])) for s in series]
    lines = ["| batch | " + " | ".join(s["label"] for s in series) + " |", "|---|" + "---|" * len(series)]
    for batch in sorted({b for run in by_run for b in run}):
        lines.append(f"| {batch} | " + " | ".join(number(run.get(batch)) for run in by_run) + " |")
    return "\n".join(lines)


def save_figure(runs: list[Path], path: Path) -> list[dict]:
    series = figure_series(runs)
    below = [(s["label"], b) for s in series for b, m in zip(s["batch"], s["mean_reward"]) if not 0 <= m <= 1]
    if below:
        raise SystemExit(f"batch means outside 0 to 1, which the figure's axis would cut off: {below}")
    path.parent.mkdir(parents=True, exist_ok=True)
    figure(series).savefig(path, format="png", metadata={"Software": None})
    return series


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path, help="a run folder written by scripts/train.py")
    parser.add_argument("--out", type=Path, default=None, help="where the result goes (default <run>/analysis)")
    parser.add_argument("--figure", type=Path, default=None, metavar="PNG",
                        help="instead of the analysis: draw mean reward per batch (cell rule) of this run and of "
                             "every --compare run on one chart, save it here, and stop")
    parser.add_argument("--compare", type=Path, nargs="+", default=[], metavar="RUN",
                        help="more run folders for --figure, drawn as Run 2, Run 3, ...")
    args = parser.parse_args()
    run = args.run.expanduser().resolve()
    if args.compare and not args.figure:
        raise SystemExit("--compare is for --figure: name the PNG to write")
    if args.figure:
        path = args.figure.expanduser().resolve()
        series = save_figure([run, *(r.expanduser().resolve() for r in args.compare)], path)
        print(figure_text(series))
        print(f"\nsaved: {path} (mean reward per batch, {NAMES[FIGURE_RULE]}; "
              + "; ".join(f"{s['label']}: {len(s['batch'])} batches, {s['attempts']} valid attempts" for s in series) + ")")
        return
    out = (args.out.expanduser().resolve() if args.out else run / "analysis")
    if REPO.resolve() in [out, *out.parents] and (REPO / "runs").resolve() not in [out, *out.parents]:
        raise SystemExit(f"{out} is inside the repository; use a folder outside it (or under runs/)")
    record, attempts, batches = load(run)
    if not attempts:
        raise SystemExit(f"no valid attempt found under {run}")
    result = analyze(record, attempts, batches)
    out.mkdir(parents=True, exist_ok=True)
    (out / "analysis.json").write_text(json.dumps(result, indent=1, default=str))
    report = text(result)
    (out / "analysis.md").write_text(report + "\n")
    (out / "plot.svg").write_text(plot(result))
    print(report)
    print(f"\nsaved: {out}/analysis.md, analysis.json, plot.svg")


if __name__ == "__main__":
    main()
