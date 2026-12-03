"""Figures for the paper on PSA and the three-population model.

Reads the JSON files written by experiments 30-33 and writes PDF figures to
``writeups/preprints/zhang_psa/figures``. Figures whose inputs are missing are skipped.

    PYTHONPATH=src python src/experiments/34_zhang_figures.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from zhang3pop import inference as inf  # noqa: E402
from zhang3pop import model  # noqa: E402

PAPER = ROOT / "paper" if (ROOT / "paper").is_dir() else ROOT / "writeups" / "preprints" / "zhang_psa"
OUT = PAPER / "figures"
RES = ROOT / "results"
DAY = model.STEPS_PER_DAY

# Categorical colours: first three slots of a palette checked for colour-vision
# deficiency on all pairs; ink and greys for everything else.
C_TPLUS, C_TMINUS, C_TP = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, GRID, SHADE = "#0b0b0b", "#52514e", "#e4e3df", "#ecebe6"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "axes.edgecolor": MUTED, "axes.linewidth": 0.6, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.labelcolor": INK, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 3, "ytick.major.size": 3,
    "lines.linewidth": 1.4, "pdf.fonttype": 42, "figure.dpi": 150, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
    "legend.frameon": False,
})


def shade_treatment(ax, days, on):
    """Shade the periods on abiraterone; ``on[k]`` applies from days[k] to days[k+1]."""
    start = None
    for k, flag in enumerate(on):
        if flag and start is None:
            start = days[k]
        if (not flag) and start is not None:
            ax.axvspan(start, days[k], color=SHADE, lw=0, zorder=0)
            start = None
    if start is not None:
        ax.axvspan(start, days[len(on)], color=SHADE, lw=0, zorder=0)


def daily_trajectory(a, x0, on_visits, interval, n_days):
    """Daily states under a schedule recorded at visits of the given interval."""
    steps_per_visit = int(round(interval / DAY)) if interval >= DAY else None
    if steps_per_visit is None:
        raise ValueError("visit interval below one day: use fine_trajectory")
    on_daily = np.repeat(np.asarray(on_visits, bool), steps_per_visit)[:n_days]
    states = model.simulate_schedule(np.asarray(x0, float), np.asarray(a, float), model.GROWTH_RATES,
                                     np.ascontiguousarray(on_daily), DAY, 1.0)
    return np.arange(len(on_daily) + 1), states, on_daily


def fig_model_behaviour():
    a = model.PATIENT_1
    x0 = model.published_start_state(a)
    n_days = 1120
    panels = []
    # Continuous abiraterone.
    panels.append(("A  Continuous therapy", *daily_trajectory(a, x0, np.ones(n_days // 28 + 1, bool), 280.0, n_days)))
    # Adaptive, decisions at every time step of the published code (0.1 day).
    states, on, _ = inf.run_policy(a, x0, 1, n_days * 10, 1.0)
    days = np.arange(n_days * 10 + 1) / DAY
    panels.append(("B  Adaptive, every 0.1 day", days, states, on))
    # Adaptive, decisions at 4-week visits.
    _, on_v, _ = inf.run_policy(a, x0, 1, n_days // 28 + 1, 280.0)
    panels.append(("C  Adaptive, every 4 weeks", *daily_trajectory(a, x0, on_v, 280.0, n_days)))

    fig, axes = plt.subplots(2, 3, figsize=(7.0, 3.9), sharex=True, gridspec_kw={"height_ratios": [1.25, 1], "hspace": 0.12, "wspace": 0.09})
    threshold = inf.PROGRESSION_FRACTION * x0.sum()
    for j, (title, days, states, on) in enumerate(panels):
        ax = axes[0, j]
        shade_treatment(ax, days, on)
        for col, colour, label in ((0, C_TPLUS, "T+"), (1, C_TP, "TP"), (2, C_TMINUS, "T$-$")):
            ax.semilogy(days, np.maximum(states[:, col], 1e-9), color=colour, label=label)
        ax.axhline(threshold, color=MUTED, lw=0.7, ls=(0, (4, 3)))
        ax.set_ylim(1e-9, 1e5)
        ax.set_yticks([1e-8, 1e-4, 1e0, 1e4])
        ax.set_title(title, loc="left", color=INK)
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        prog = np.nonzero(states[:, 2] >= threshold)[0]
        if prog.size:
            t_prog = days[prog[0]]
            for row in (0, 1):
                axes[row, j].axvline(t_prog, color=INK, lw=0.7)
            side = 1 if j == 0 else -1
            ax.annotate(f"progression\nday {t_prog:.0f}", xy=(t_prog, 3e-7), xytext=(4 * side, 0), textcoords="offset points",
                        ha="left" if side > 0 else "right", va="center", fontsize=7, color=INK)
        ax2 = axes[1, j]
        shade_treatment(ax2, days, on)
        ax2.plot(days, states[:, 3] / states[0, 3], color=INK, lw=1.2)
        ax2.axhline(0.5, color=MUTED, lw=0.5, ls=(0, (1, 2)))
        ax2.set_ylim(0, 1.15)
        ax2.set_xlim(0, n_days)
        ax2.set_xticks([0, 280, 560, 840])
        if j == 1:
            ax2.set_xlabel("Days since first abiraterone dose")
        ax2.grid(axis="y", color=GRID, lw=0.5)
        ax2.set_axisbelow(True)
        if j:
            ax.tick_params(labelleft=False)
            ax2.tick_params(labelleft=False)
    axes[0, 0].set_ylabel("Cell density (model units)")
    axes[1, 0].set_ylabel("PSA / baseline")
    axes[0, 0].legend(loc="center right", ncol=1, handlelength=1.4, borderaxespad=0.6, bbox_to_anchor=(1.0, 0.56))
    axes[0, 0].annotate("progression threshold", xy=(1112, threshold), xytext=(0, -3), textcoords="offset points",
                        ha="right", va="top", fontsize=6.5, color=MUTED)
    fig.savefig(OUT / "fig1_model_behaviour.pdf")
    plt.close(fig)


def fig_information():
    path = RES / "zhang_information.json"
    if not path.exists():
        return
    d = json.loads(path.read_text())
    names = d["param_names"]
    label = {"a12": r"$a_{12}$", "a13": r"$a_{13}$", "a21": r"$a_{21}$", "a23": r"$a_{23}$", "a31": r"$a_{31}$",
             "a32": r"$a_{32}$", "x1_0": r"$x_{1}(0)$", "x2_0": r"$x_{2}(0)$", "x3_0": r"$x_{3}(0)$", "rho": r"$\rho$"}
    sensitive = ["a12", "a21", "x1_0", "x2_0"]
    resistant = ["a13", "a23", "a31", "a32", "x3_0"]
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.6), sharex="col", gridspec_kw={"hspace": 0.14, "wspace": 0.16})
    for j, name in enumerate(("adaptive", "continuous")):
        s = d[name]
        days = np.array(s["visit_days"])
        jac = np.array(s["jacobian"])
        on = np.array(s["on"], bool)
        ax = axes[0, j]
        shade_treatment(ax, days, on)
        # Largest absolute sensitivity within each group at each visit.
        g_sens = np.abs(jac[:, [names.index(n) for n in sensitive]]).max(axis=1)
        g_res = np.abs(jac[:, [names.index(n) for n in resistant]]).max(axis=1)
        ax.semilogy(days, np.maximum(g_sens, 1e-7), color=C_TPLUS, marker="o", ms=2.6, label="T+/TP parameters")
        ax.semilogy(days, np.maximum(g_res, 1e-7), color=C_TMINUS, marker="o", ms=2.6, label="T$-$ parameters")
        ax.axhline(d["sigma"], color=MUTED, lw=0.6, ls=(0, (4, 3)))
        ax.set_ylim(1e-7, 40)
        ax.set_title("A  Adaptive therapy" if name == "adaptive" else "B  Continuous therapy", loc="left")
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        ax.axvline(s["ttp_d"], color=INK, lw=0.7)
        det = s["detection_visit"] * 28
        ax.axvline(det, color=C_TMINUS, lw=0.7, ls=(0, (2, 2)))
        ax.annotate("T$-$ first\ndetectable", xy=(det, 6e-7), xytext=(-3, 0), textcoords="offset points", ha="right", va="center", fontsize=6.5, color=INK)
        ax.annotate("progression", xy=(s["ttp_d"], 2.5e-5), xytext=(-3, 0), textcoords="offset points", ha="right", va="center", fontsize=6.5, color=INK)
        ax2 = axes[1, j]
        shade_treatment(ax2, days, on)
        # Best case for each parameter: every other parameter known exactly.
        info = np.cumsum((jac / d["sigma"]) ** 2, axis=0)
        single = 1.0 / np.sqrt(np.maximum(info, 1e-300))
        styles = {"a12": (C_TPLUS, "-"), "a21": (C_TPLUS, (0, (4, 2))), "a31": (C_TMINUS, "-"), "a32": (C_TMINUS, (0, (4, 2))), "x3_0": (C_TMINUS, (0, (1, 1.5)))}
        for n, (colour, ls) in styles.items():
            ax2.semilogy(days[1:], np.minimum(single[1:, names.index(n)], 1e12), color=colour, ls=ls, label=label[n])
        ax2.axhline(1.0, color=MUTED, lw=0.6, ls=(0, (4, 3)))
        ax2.set_ylim(1e-3, 1e8)
        ax2.set_yticks([1e-2, 1e0, 1e2, 1e4, 1e6, 1e8])
        ax2.axvline(s["ttp_d"], color=INK, lw=0.7)
        ax2.axvline(det, color=C_TMINUS, lw=0.7, ls=(0, (2, 2)))
        ax2.grid(axis="y", color=GRID, lw=0.5)
        ax2.set_axisbelow(True)
        ax2.set_xlabel("Days since first abiraterone dose")
        ax2.set_xlim(0, days[-1] + 6)
    axes[0, 0].set_ylabel(r"Largest $|\partial \log \mathrm{PSA} / \partial \log \theta|$")
    axes[1, 0].set_ylabel("Best-case SD of log-parameter")
    axes[0, 0].legend(loc="lower left", borderaxespad=0.3, handlelength=1.6, bbox_to_anchor=(0.03, 0.2))
    handles, labels = axes[1, 1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, handlelength=2.2, columnspacing=1.6, bbox_to_anchor=(0.5, -0.045))
    axes[0, 0].annotate("PSA error SD", xy=(36, d["sigma"]), xytext=(0, -8), textcoords="offset points", fontsize=6.5, color=MUTED)
    axes[1, 0].annotate("100% relative error", xy=(36, 1.0), xytext=(0, 3), textcoords="offset points", fontsize=6.5, color=MUTED)
    fig.savefig(OUT / "fig2_information.pdf")
    plt.close(fig)


def fig_profiles():
    path = RES / "zhang_profiles.json"
    if not path.exists():
        return
    d = json.loads(path.read_text())
    cutoffs = d["cutoff_visits"]
    params = [("a12", r"$a_{12}$"), ("a21", r"$a_{21}$"), ("a31", r"$a_{31}$"), ("a32", r"$a_{32}$"), ("x3_0", r"$x_{3}(0)$")]
    shades = ["#b9cdea", "#7fa8dd", "#2a78d6", "#12365f"]
    fig, axes = plt.subplots(1, 5, figsize=(7.0, 1.95), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, (name, lab) in zip(axes, params):
        for c, colour in zip(cutoffs, shades):
            p = d["profiles"][f"{name}@{c}"]
            ax.semilogx(p["grid"], np.minimum(p["deviance"], 30), color=colour, lw=1.3, label=f"day {c * 28}")
        ax.axhline(3.84, color=MUTED, lw=0.6, ls=(0, (4, 3)))
        ax.axvline(d["truth"][name], color=INK, lw=0.6)
        ax.set_ylim(0, 12)
        ax.set_xlabel(lab)
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        if name == "x3_0":
            ax.set_xticks([1e-8, 1e-4, 1e0])
    axes[0].set_ylabel("Profile deviance")
    axes[2].legend(loc="upper center", title="PSA data up to", title_fontsize=7, handlelength=1.3, borderaxespad=0.6, labelspacing=0.25)
    fig.savefig(OUT / "fig3_profiles.pdf")
    plt.close(fig)


def fig_forecast():
    path = RES / "zhang_forecast.json"
    if not path.exists():
        return
    d = json.loads(path.read_text())
    a = model.PATIENT_1
    x0 = model.published_start_state(a)
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.6), gridspec_kw={"height_ratios": [1, 1.35], "hspace": 0.42, "wspace": 0.18})
    for j, name in enumerate(("adaptive", "continuous")):
        truth = d["truth"][name]
        n = len(truth["obs_over_baseline"])
        visit_days = np.arange(n) * d["interval_d"]
        on_visits = np.array(truth["on"], bool)
        n_days = int(visit_days[-1])
        days, states, on_daily = daily_trajectory(a, x0, on_visits, 280.0, n_days)
        ax = axes[0, j]
        shade_treatment(ax, days, on_daily)
        ax.plot(days, states[:, 3] / states[0, 3], color=MUTED, lw=1.0, label="model PSA")
        ax.plot(visit_days, truth["obs_over_baseline"], ls="none", marker="o", ms=3.0, mfc="white", mec=INK, mew=0.8,
                label="observed (CV 10%)")
        ax.axvline(truth["ttp_d"], color=INK, lw=0.7)
        ax.set_ylim(0, 1.3)
        ax.set_xlim(0, n_days)
        ax.set_title(("A  Adaptive therapy" if name == "adaptive" else "B  Continuous therapy"), loc="left")
        ax.set_xlabel("Days since first abiraterone dose")
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)

        ax2 = axes[1, j]
        res = sorted((r for r in d["results"] if r["name"] == name), key=lambda r: r["cutoff"])
        top = 900.0 if name == "adaptive" else 700.0
        for i, r in enumerate(res):
            q = [top * 1.5 if v is None else v for v in r["forecast"][name]["quantiles_d"]]
            ax2.plot([i, i], [q[0], min(q[6], top)], color="#9bbbe6", lw=1.3, solid_capstyle="butt")
            if q[6] > top:
                ax2.plot([i], [top], marker="^", color="#9bbbe6", ms=4, clip_on=False)
            ax2.plot([i, i], [q[2], min(q[4], top)], color=C_TPLUS, lw=4.5, solid_capstyle="butt")
            ax2.plot([i], [q[3]], marker="o", ms=3.8, mfc="white", mec=INK, mew=0.9, ls="none")
            ax2.plot([i - 0.32, i + 0.32], [r["cutoff_day"]] * 2, color=MUTED, lw=0.8, ls=(0, (2, 1.5)))
        ax2.axhline(truth["ttp_d"], color=C_TMINUS, lw=1.2)
        ax2.set_ylim(0, top)
        ax2.set_xticks(range(len(res)))
        ax2.set_xticklabels([f"{r['cutoff_day']:.0f}" for r in res])
        ax2.set_xlabel("PSA data available up to day")
        ax2.grid(axis="y", color=GRID, lw=0.5)
        ax2.set_axisbelow(True)
        ax2.set_xlim(-0.6, len(res) - 0.4)
    axes[0, 0].set_ylabel("PSA / baseline")
    axes[1, 0].set_ylabel("Predicted day of progression")
    axes[0, 1].legend(loc="upper left", handlelength=1.4, borderaxespad=0.3)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=C_TMINUS, lw=1.2, label="actual"),
               Line2D([], [], marker="o", mfc="white", mec=INK, mew=0.9, ls="none", ms=3.8, label="posterior median"),
               Line2D([], [], color=C_TPLUS, lw=4.5, label="50% interval"),
               Line2D([], [], color="#9bbbe6", lw=1.3, label="95% interval"),
               Line2D([], [], color=MUTED, lw=0.8, ls=(0, (2, 1.5)), label="day of last PSA")]
    fig.legend(handles=handles, loc="lower center", ncol=5, handlelength=1.6, columnspacing=1.2, bbox_to_anchor=(0.5, -0.05))
    fig.savefig(OUT / "fig4_forecast.pdf")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig_model_behaviour()
    fig_information()
    fig_profiles()
    fig_forecast()
    print("figures written to", OUT)
