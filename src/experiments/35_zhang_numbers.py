"""Write every number and table used in the paper from the result files.

Reads ``results/zhang_*.json`` and writes ``numbers.tex`` and ``table_*.tex`` to
``writeups/preprints/zhang_psa``. Nothing in the manuscript is typed by hand
except values quoted from other papers.

    PYTHONPATH=src python src/experiments/35_zhang_numbers.py
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from zhang3pop import model  # noqa: E402

RES = ROOT / "results"
OUT = ROOT / "paper" if (ROOT / "paper").is_dir() else ROOT / "writeups" / "preprints" / "zhang_psa"
CODE_URL = r"\url{https://github.com/alekseiprikhodko/psa-adaptive-therapy-identifiability}"


def sci(x: float, digits: int = 1) -> str:
    """LaTeX scientific notation, e.g. 5.5\\times10^{-9}; a mantissa that rounds to 1 is dropped."""
    if x == 0:
        return "0"
    e = int(math.floor(math.log10(abs(x))))
    m = round(x / 10**e, digits)
    if m >= 10:
        m, e = m / 10, e + 1
    if abs(m - 1) < 1e-12:
        return rf"10^{{{e}}}"
    return rf"{m:.{digits}f}\times10^{{{e}}}"


def num(x: float) -> str:
    """Compact formatting for bounds on the SD of a log-parameter."""
    if x is None or not math.isfinite(x):
        return "--"
    if x >= 1e4:
        return r"$>10^{4}$"
    if x >= 1000:
        return f"${sci(x, 1)}$"
    if x >= 10:
        return f"{x:.0f}"
    if x >= 1:
        return f"{x:.1f}"
    return f"{x:.2f}"


def days(x) -> str:
    return "--" if x is None else f"{x:.0f}"


def write_plain_abstract(macros: dict[str, str]) -> None:
    """Plain-text abstract for the arXiv metadata form, with every macro expanded."""
    import re

    tex = (OUT / "main.tex").read_text()
    m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.S)
    if not m:
        return
    text = m.group(1).replace("\\noindent", "").strip()
    for key in sorted(macros, key=len, reverse=True):
        text = re.sub(r"\\" + key + r"(\{\})?(?![A-Za-z])", lambda _m, v=macros[key]: v, text)
    if re.search(r"\\(fc|prof|lead|ratio|growth)[A-Za-z]+", text):
        return                                   # results still missing; do not write a partial abstract
    text = text.replace("\\%", "%").replace("--", "-").replace("~", " ").replace("$", "")
    text = re.sub(r"\s+", " ", text)
    (OUT / "arxiv_abstract.txt").write_text(text + "\n")


def main() -> None:
    macros: dict[str, str] = {"codeurl": CODE_URL}
    rep = json.loads((RES / "zhang_reproduction.json").read_text())
    info = json.loads((RES / "zhang_information.json").read_text())

    # ---------- Reproduction ----------
    def cell(v):
        return "--" if v is None else f"{v:,}".replace(",", "{,}") if isinstance(v, int) else f"{v:.1f}"

    lines = [r"\begin{tabular}{llrrrrrr}", r"\toprule",
             r" & & \multicolumn{3}{c}{Published} & \multicolumn{3}{c}{Port of published code} \\",
             r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
             r"Patient & Regimen & 5\% \Tm & 90\% \Tm & Dose (\%) & 5\% \Tm & 90\% \Tm & Dose (\%) \\", r"\midrule"]
    label = {"SOC": "Continuous", "Metronomic": "Metronomic", "Adaptive": "Adaptive"}
    for pat, pname in (("patient1", r"\#1"), ("patient2", r"\#2")):
        for treatment in ("SOC", "Metronomic", "Adaptive"):
            r = rep["table1"][f"{pat}/{treatment}"]
            pub, port = r["published"], r["port"]
            pub_dose = "$<$1.0" if (pat == "patient2" and treatment == "Adaptive") else f"{pub[2]:.1f}"
            lines.append(f"{pname if treatment == 'SOC' else ''} & {label[treatment]} & {cell(pub[0])} & {cell(pub[1])} & {pub_dose} & "
                         f"{cell(port[0])} & {cell(port[1])} & {port[2]:.1f} \\\\")
        if pat == "patient1":
            lines.append(r"\addlinespace")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "table_repro.tex").write_text("\n".join(lines) + "\n")

    ext = rep["extended_window_patient1_adaptive"]
    macros["extNinety"] = f"{ext['time_to_90pct']:,}".replace(",", "{,}")
    growth = ext["tminus_growth_factor_per_cycle"]
    macros["growthPerCycle"] = f"{np.median(growth[:5]):.0f}"
    assert all(abs(g - np.median(growth[:5])) < 1.0 for g in growth[:5]), growth
    macros["extDensitySeventh"] = f"{ext['tminus_density_at_treatment_starts'][6]:.0f}"
    first = ext["first_treatment_step"]
    soc = rep["table1"]["patient1/SOC"]
    macros["socNinetyFromDose"] = f"{soc['port'][1] - soc['first_treatment_step']:,}".replace(",", "{,}")
    macros["adNinetyFromDose"] = f"{ext['time_to_90pct'] - first:,}".replace(",", "{,}")
    macros["startTminus"] = f"${sci(rep['patient1_start_state'][2])}$"
    v90 = [v["time_to_90pct"] for v in rep["extended_window_variants_patient1_adaptive"]
           if (v["initial_fraction"], v["withdraw_fraction"]) != (0.4, 0.4)]   # the three variants that differ from the code
    assert all(t is not None for t in v90)
    macros["extNinetyMin"] = f"{min(v90):,}".replace(",", "{,}")
    macros["extNinetyMax"] = f"{max(v90):,}".replace(",", "{,}")

    scan = rep["monitoring_interval_scan"]
    macros["ttpContinuous"] = days(scan["28 d"]["ttp_continuous_d"])
    macros["ttpAdaptiveEveryStep"] = days(scan["0.1 d"]["ttp_adaptive_d"])
    macros["ratioEveryStep"] = f"{scan['0.1 d']['ratio']:.1f}"
    macros["cycleEveryStep"] = days(scan["0.1 d"]["cycle_lengths_d"][0])
    macros["onDaysEveryStep"] = f"{scan['0.1 d']['on_fraction_until_progression'] * scan['0.1 d']['cycle_lengths_d'][0]:.0f}"
    macros["ttpAdaptiveVisit"] = days(scan["28 d"]["ttp_adaptive_d"])
    macros["ratioVisit"] = f"{scan['28 d']['ratio']:.1f}"
    visit_ratios = [scan[k]["ratio"] for k in ("7 d", "14 d", "28 d", "56 d")]
    macros["ratioVisitMin"] = f"{min(visit_ratios):.1f}"
    macros["ratioVisitMax"] = f"{max(visit_ratios):.1f}"

    ic = rep["initial_resistant_density_scan_28d"]
    keys = list(ic)
    lines = [r"\begin{tabular}{lrrrr}", r"\toprule",
             r" & \multicolumn{2}{c}{Time to progression (days)} & & \\", r"\cmidrule(lr){2-3}",
             r" & Continuous & Adaptive & Ratio & Restarts \\", r"\midrule",
             r"\multicolumn{5}{l}{\emph{Interval between PSA readings}} \\"]
    for k, lab in (("0.1 d", "every step (0.1 day)"), ("7 d", "1 week"), ("14 d", "2 weeks"), ("28 d", "4 weeks"), ("56 d", "8 weeks")):
        r = scan[k]
        lines.append(f"{lab} & {days(r['ttp_continuous_d'])} & {days(r['ttp_adaptive_d'])} & {r['ratio']:.2f} & {r['treatment_restarts_before_progression']} \\\\")
    lines += [r"\addlinespace", r"\multicolumn{5}{l}{\emph{Initial \Tm{} density (fraction of tumour)}} \\"]
    for k in keys:
        r = ic[k]
        dens = f"{float(k):.0f}" if float(k) >= 1 else f"${sci(float(k))}$"
        lines.append(f"{dens} (${sci(r['fraction'], 0)}$) & {days(r['ttp_continuous_d'])} & {days(r['ttp_adaptive_d'])} & {r['ratio']:.2f} & {r['treatment_restarts_before_progression']} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "table_visits.tex").write_text("\n".join(lines) + "\n")
    macros["perDecadeContinuous"] = f"{math.log(10) / model.GROWTH_RATES[2] / model.STEPS_PER_DAY:.0f}"
    k0, k1 = keys[0], keys[1]
    macros["perDecadeAdaptive"] = f"{(ic[k0]['ttp_adaptive_d'] - ic[k1]['ttp_adaptive_d']) / math.log10(float(k1) / float(k0)):.0f}"

    # ---------- Information ----------
    names = info["param_names"]
    ad, co = info["adaptive"], info["continuous"]
    on = np.array(ad["on"], bool)
    restarts = (np.nonzero(np.diff(on.astype(int)) == 1)[0] + 1).tolist()
    v1, v2, v_end = restarts[0], restarts[1], len(ad["visit_days"]) - 1
    jac = np.abs(np.array(ad["jacobian"]))
    res_cols = [names.index(n) for n in ("a13", "a23", "a31", "a32", "x3_0")]
    s1 = jac[: v1 + 1][:, res_cols].max()
    s2 = jac[v1 + 1: v2 + 1][:, res_cols].max()
    macros["sensResCycleOne"] = f"${sci(10 ** math.ceil(math.log10(s1)), 0)}$"
    macros["sensResCycleTwo"] = f"{math.ceil(s2 * 100) / 100:.2f}"
    macros["crbResMinTwo"] = num(float(np.min(np.array(ad["crb_sd"]["all"], float)[v2][res_cols])))
    macros["detectAdaptiveDay"] = days(ad["detection_visit"] * 28)
    macros["detectContinuousDay"] = days(co["detection_visit"] * 28)
    macros["leadAdaptiveBase"] = days(ad["ttp_d"] - ad["detection_visit"] * 28)
    macros["leadContinuousBase"] = days(co["ttp_d"] - co["detection_visit"] * 28)
    n0 = sum(ad["populations"][0])
    macros["resFracBeforeDetect"] = f"{100 * ad['populations'][ad['detection_visit'] - 1][2] / n0:.1f}"
    nadir = min(co["psa_over_baseline"])
    macros["nadirPercent"] = f"{100 * nadir:.1f}"
    b_on = nadir * n0
    x_d = (math.exp(1.96 * info["sigma"]) - 1) * b_on
    k3, r3 = model.K_TMINUS, model.GROWTH_RATES[2]
    lead = math.log((0.5 * n0 / (k3 - 0.5 * n0)) * ((k3 - x_d) / x_d)) / r3 / model.STEPS_PER_DAY
    macros["leadFormula"] = f"{lead:.0f}"

    crb_c = np.array(ad["crb_sd"]["alpha_only"], float)
    crb_a = np.array(ad["crb_sd"]["all"], float)
    order = ["a12", "a21", "x1_0", "x2_0", "rho", "a13", "a23", "a31", "a32", "x3_0"]
    tex = {"a12": "$a_{12}$", "a21": "$a_{21}$", "a13": "$a_{13}$", "a23": "$a_{23}$", "a31": "$a_{31}$", "a32": "$a_{32}$",
           "x1_0": "$x_1(0)$", "x2_0": "$x_2(0)$", "x3_0": "$x_3(0)$", "rho": r"$\rho$"}
    lines = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
             rf" & \multicolumn{{2}}{{c}}{{End of cycle 1 (day {v1 * 28})}} & \multicolumn{{2}}{{c}}{{End of cycle 2 (day {v2 * 28})}} & \multicolumn{{2}}{{c}}{{After progression (day {v_end * 28})}} \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
             r"Parameter & Coefficients & All & Coefficients & All & Coefficients & All \\", r"\midrule"]
    for n in order:
        j = names.index(n)
        row = [tex[n]]
        for v in (v1, v2, v_end):
            row.append(num(crb_c[v][j]) if j < 6 else "")
            row.append(num(crb_a[v][j]))
        lines.append(" & ".join(row) + r" \\")
        if n == "rho":
            lines.append(r"\addlinespace")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "table_crb.tex").write_text("\n".join(lines) + "\n")
    macros["crbAonetwoCoefTwo"] = num(crb_c[v2][names.index("a12")])
    macros["crbAtwooneCoefTwo"] = num(crb_c[v2][names.index("a21")])
    macros["crbAonetwoAllTwo"] = num(crb_a[v2][names.index("a12")])
    macros["crbAtwooneAllTwo"] = num(crb_a[v2][names.index("a21")])
    macros["crbAthreeoneAllEnd"] = num(crb_a[v_end][names.index("a31")])
    macros["crbAthreetwoAllEnd"] = num(crb_a[v_end][names.index("a32")])
    macros["crbXthreeAllEnd"] = num(crb_a[v_end][names.index("x3_0")])

    grid = info["lead_time_grid"]
    base_x3 = grid[0]["x3_0"]

    def pick(policy, visit_days=28, sigma=0.1, x3=None, floor=False):
        for g in grid:
            if (g["policy"] == policy and g["visit_days"] == visit_days and abs(g["sigma"] - sigma) < 1e-9
                    and abs(g["x3_0"] / (base_x3 if x3 is None else x3) - 1) < 1e-6 and (("assay_floor_frac" in g) == floor)):
                return g
        raise KeyError((policy, visit_days, sigma, x3, floor))

    all_leads = []
    lines = [r"\begin{tabular}{lrrrr}", r"\toprule",
             r" & \multicolumn{2}{c}{Continuous} & \multicolumn{2}{c}{Adaptive} \\", r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
             r"Condition & Lead (d) & TTP (d) & Lead (d) & TTP (d) \\", r"\midrule"]

    def add(label_text, **kw):
        c, a = pick("continuous", **kw), pick("adaptive", **kw)
        all_leads.extend([c["lead_d"], a["lead_d"]])
        lines.append(f"{label_text} & {days(c['lead_d'])} & {days(c['ttp_d'])} & {days(a['lead_d'])} & {days(a['ttp_d'])} \\\\")

    add(r"Reference: visits every 4 weeks, $\sigma = 0.1$")
    lines.append(r"\addlinespace")
    add(r"$\sigma = 0.05$", sigma=0.05)
    add(r"$\sigma = 0.2$", sigma=0.2)
    add(r"Visits every 2 weeks", visit_days=14)
    add(r"Visits every week", visit_days=7)
    add(r"Visits every week, $\sigma = 0.05$", visit_days=7, sigma=0.05)
    add(r"Visits every week, $\sigma = 0.2$", visit_days=7, sigma=0.2)
    add(r"Additional assay error, SD 0.5\% of baseline", floor=True)
    lines.append(r"\addlinespace")
    for x3 in (1e-6, 1e-3, 1.0):
        add(rf"Initial \Tm{{}} density {'1' if x3 == 1.0 else '$' + sci(x3, 0) + '$'}", x3=x3)
    mats = info["matrices_without_tminus"]
    lc = [m["continuous"]["lead_d"] for m in mats]
    la = [m["adaptive"]["lead_d"] for m in mats]
    tc = [m["continuous"]["ttp_d"] for m in mats]
    ta = [m["adaptive"]["ttp_d"] for m in mats]
    all_leads.extend(lc + la)
    lines.append(r"\addlinespace")
    lines.append(f"Twelve competition matrices & {min(lc):.0f}--{max(lc):.0f} & {min(tc):.0f}--{max(tc):.0f} & {min(la):.0f}--{max(la):.0f} & {min(ta):.0f}--{max(ta):.0f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "table_lead.tex").write_text("\n".join(lines) + "\n")
    # Every entry of the grid, not only the rows shown.
    all_leads.extend(g["lead_d"] for g in grid)
    macros["leadMinDays"] = f"{min(all_leads):.0f}"
    macros["leadMaxDays"] = f"{max(all_leads):.0f}"
    macros["leadMinWeeks"] = f"{math.floor(min(all_leads) / 7):.0f}"
    macros["leadMaxWeeks"] = f"{math.ceil(max(all_leads) / 7):.0f}"
    macros["matrixRatioMin"] = f"{min(a / c for a, c in zip(ta, tc)):.2f}"
    macros["matrixRatioMax"] = f"{max(a / c for a, c in zip(ta, tc)):.2f}"

    # ---------- Profiles ----------
    prof_path = RES / "zhang_profiles.json"
    if prof_path.exists():
        prof = json.loads(prof_path.read_text())
        cut = prof["cutoff_visits"]

        def interval(name, c, level=3.84):
            """Likelihood interval by log-linear interpolation of the deviance between grid points.

            Returns (lower, upper, open_below, open_above); an open end means the
            deviance stays below the level out to the edge of the grid.
            """
            p = prof["profiles"][f"{name}@{c}"]
            g, d = np.log(np.array(p["grid"])), np.array(p["deviance"])
            inside = np.nonzero(d < level)[0]
            lo_i, hi_i = inside.min(), inside.max()
            lo = g[0] if lo_i == 0 else g[lo_i - 1] + (g[lo_i] - g[lo_i - 1]) * (d[lo_i - 1] - level) / (d[lo_i - 1] - d[lo_i])
            hi = g[-1] if hi_i == len(g) - 1 else g[hi_i] + (g[hi_i + 1] - g[hi_i]) * (level - d[hi_i]) / (d[hi_i + 1] - d[hi_i])
            return float(np.exp(lo)), float(np.exp(hi)), bool(lo_i == 0), bool(hi_i == len(g) - 1)

        def max_dev(name, c):
            return float(np.max(prof["profiles"][f"{name}@{c}"]["deviance"]))

        tags = ["One", "Two", "Pre", "End"]
        macros["profDayPre"], macros["profDayEnd"] = str(cut[2] * 28), str(cut[3] * 28)
        for c, tag in zip(cut, tags):
            for name, key in (("a12", "Aonetwo"), ("a21", "Atwoone"), ("a32", "Athreetwo")):
                lo, hi, open_lo, open_hi = interval(name, c)
                if open_lo and open_hi:
                    text = "unbounded"
                else:
                    text = f"{lo:.2f}--{'1' if open_hi else f'{hi:.2f}'}"
                macros[f"prof{key}{tag}"] = text
            lo, hi, open_lo, open_hi = interval("x3_0", c)
            assert open_lo, "expected no lower bound on the initial resistant density"
            macros[f"profXthreeUpper{tag}"] = f"${sci(hi, 0)}$"
            macros[f"profAthreeoneMaxDev{tag}"] = f"{max_dev('a31', c):.2f}"
        macros["profCycleOneMaxDev"] = f"{max(max_dev(n, cut[0]) for n in ('a12', 'a21', 'a31', 'a32')):.2f}"

    # ---------- Forecasts ----------
    fc_path = RES / "zhang_forecast.json"
    if fc_path.exists():
        fc = json.loads(fc_path.read_text())
        st = fc["settings"]
        macros["fcWalkers"] = str(st["walkers"])
        macros["fcSteps"] = f"{st['steps']:,}".replace(",", "{,}")
        macros["fcBurn"] = f"{st['burn']:,}".replace(",", "{,}")
        truth = fc["truth"]
        macros["fcTruthAdaptive"] = days(truth["adaptive"]["ttp_d"])
        macros["fcTruthContinuous"] = days(truth["continuous"]["ttp_d"])
        rs = [v * 28 for v in truth["adaptive"]["restart_visits"] if v * 28 < truth["adaptive"]["ttp_d"]]
        macros["fcRestartDays"] = " and ".join(str(v) for v in rs)
        res = {(r["name"], r["cutoff"]): r for r in fc["results"]}
        macros["fcRhatMax"] = f"{max(r['rhat_max'] for r in fc['results']):.2f}"
        macros["fcGapMax"] = f"{max(r['ensemble_median_gap_sd'] for r in fc['results']):.2f}"

        def q(r, policy, i):
            v = r["forecast"][policy]["quantiles_d"][i]
            return r"more than ten years" if v is None else f"{v:.0f}"

        cuts = truth["adaptive"]["cutoffs"]
        c0, c1, c2 = cuts[0], cuts[1], cuts[2]
        macros["fcCutOne"], macros["fcCutTwo"] = str(c1 * 28), str(c2 * 28)
        for c, tag in ((c0, "Zero"), (c1, "One"), (c2, "Two")):
            r = res[("adaptive", c)]
            macros[f"fcAdaptive{tag}Lo"] = q(r, "adaptive", 0)
            macros[f"fcAdaptive{tag}Hi"] = q(r, "adaptive", 6)
        r2 = res[("adaptive", c2)]
        macros["fcAdaptiveTwoPYear"] = f"{r2['forecast']['adaptive']['p_within_365d_of_cutoff']:.2f}"
        macros["fcAdaptiveTwoRemaining"] = days(truth["adaptive"]["ttp_d"] - c2 * 28)
        last = res[("adaptive", cuts[-1])]
        prev = res[("adaptive", cuts[-2])]
        macros["fcAdaptiveLastSentence"] = (
            f"on day {cuts[-2] * 28} the interval is {q(prev, 'adaptive', 0)} to {q(prev, 'adaptive', 6)} days and on day "
            f"{cuts[-1] * 28}, {truth['adaptive']['ttp_d'] - cuts[-1] * 28:.0f} days before progression, it is {q(last, 'adaptive', 0)} to {q(last, 'adaptive', 6)} days."
        )

        # Decomposition of the forecast at the first non-trivial cut-off by the initial T- density.
        samples = np.load(RES / "zhang_forecast_samples.npz")
        for name, tag in (("adaptive", "Adaptive"), ("continuous", "Continuous")):
            c = truth[name]["cutoffs"][1]
            th = samples[f"{name}_{c}_draws"]
            ttp = samples[f"{name}_{c}_ttp_{name}"]
            ok = np.isfinite(ttp)
            lx = th[ok, 8] / math.log(10)
            design = np.vstack([np.ones(ok.sum()), lx]).T
            coef, *_ = np.linalg.lstsq(design, ttp[ok], rcond=None)
            resid = ttp[ok] - design @ coef
            r2 = 1 - resid.var() / ttp[ok].var()
            macros[f"fc{tag}DecompDay"] = str(c * 28)
            macros[f"fc{tag}DecompRsq"] = f"{r2:.2f}"
            macros[f"fc{tag}DecompPct"] = f"{100 * r2:.0f}"
            macros[f"fc{tag}DecompSlope"] = f"{-coef[1]:.0f}"
            macros[f"fc{tag}DecompResid"] = f"{np.percentile(np.abs(resid), 95):.0f}"
            q = np.percentile(lx, [97.5])[0]
            macros[f"fc{tag}DecompXthreeUpper"] = f"$10^{{{q:.0f}}}$"
            r = res[(name, c)]
            qq = r["forecast"][name]["quantiles_d"]
            macros[f"fc{tag}DecompLo"], macros[f"fc{tag}DecompMed"], macros[f"fc{tag}DecompHi"] = (f"{qq[0]:.0f}", f"{qq[3]:.0f}", f"{qq[6]:.0f}")
            last = res[(name, truth[name]["cutoffs"][-1])]["forecast"][name]["quantiles_d"]
            first_detected = [cc for cc in truth[name]["cutoffs"][2:]]
        macros["fcAdaptiveOneMed"] = f"{res[('adaptive', c1)]['forecast']['adaptive']['quantiles_d'][3]:.0f}"
        macros["fcAdaptiveZeroMed"] = f"{res[('adaptive', c0)]['forecast']['adaptive']['quantiles_d'][3]:.0f}"
        macros["fcAdaptiveZeroNone"] = f"{res[('adaptive', c0)]['forecast']['adaptive']['p_no_progression_in_horizon']:.2f}"
        # Width of the 95% interval once the resistant population has emerged (last three cut-offs).
        widths = []
        for name in ("adaptive", "continuous"):
            for cc in truth[name]["cutoffs"][-3:]:
                qq = res[(name, cc)]["forecast"][name]["quantiles_d"]
                widths.append(qq[6] - qq[0])
        macros["fcLateWidthMax"] = f"{math.ceil(max(widths)):.0f}"
        cover = []
        for name in ("adaptive", "continuous"):
            for cc in truth[name]["cutoffs"]:
                qq = res[(name, cc)]["forecast"][name]["quantiles_d"]
                hi = math.inf if qq[6] is None else qq[6]
                cover.append(qq[0] <= truth[name]["ttp_d"] <= hi)
        macros["fcCoverage"] = f"{sum(cover)} of {len(cover)}"

        lines = [r"\begin{tabular}{rrrrrrr}", r"\toprule",
                 r"Last PSA (day) & Median & 50\% interval & 95\% interval & $P_{56}$ & $P_{365}$ & Actual \\", r"\midrule"]
        for name, policy in (("adaptive", "adaptive"), ("continuous", "continuous")):
            lines.append(rf"\multicolumn{{7}}{{l}}{{\emph{{{name.capitalize()} therapy}}}} \\")
            for c in truth[name]["cutoffs"]:
                r = res[(name, c)]
                f = r["forecast"][policy]
                qq = f["quantiles_d"]

                def s(v):
                    return r"$>$10 y" if v is None else f"{v:.0f}"

                lines.append(f"{c * 28} & {s(qq[3])} & {s(qq[2])}--{s(qq[4])} & {s(qq[0])}--{s(qq[6])} & "
                             f"{f['p_within_56d_of_cutoff']:.2f} & {f['p_within_365d_of_cutoff']:.2f} & {truth[name]['ttp_d']:.0f} \\\\")
            if name == "adaptive":
                lines.append(r"\addlinespace")
        lines += [r"\bottomrule", r"\end{tabular}"]
        (OUT / "table_forecast.tex").write_text("\n".join(lines) + "\n")

    write_plain_abstract(macros)

    body = "% Generated by src/experiments/35_zhang_numbers.py; do not edit.\n"
    body += "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros.items())
    (OUT / "numbers.tex").write_text(body)
    for k, v in macros.items():
        print(f"{k:28s} {v}")


if __name__ == "__main__":
    main()
