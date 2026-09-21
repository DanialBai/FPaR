"""Publish the hidden-class membership transition figure, tables, Source Data and TeX values.

Reads the independently validated run under outputs/six_area_hidden_membership_transition_v1
and writes the main-text figure `fig_05_hidden_membership_transition`, panel Source Data,
Supplementary Source Data, two Supplementary LaTeX tables and manuscript value macros into
the writing repository. Run with CES_env Python.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnnotationBbox, DrawingArea, HPacker, TextArea
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from generate_paper1_parametric_price_response_figures import CASE_STRESSES

ROOT = Path(__file__).resolve().parents[1]
WRITING = ROOT.parent / "Household Fuel Price Risk Paper"
LAYER = ROOT / "outputs/six_area_hidden_membership_transition_v1"
FIGURES = WRITING / "paper1/figures"
PANEL_SOURCE = FIGURES / "source_data"
SI_SOURCE = WRITING / "paper1/supplementary/source_data"
TABLES = WRITING / "paper1/supplementary/sections/tables"
STEM = "fig_05_hidden_membership_transition"

CITIES = ["Bristol, City of", "Manchester", "Liverpool", "Birmingham", "Solihull", "Westminster"]
SHORT = {x: x.replace(", City of", "") for x in CITIES}
GROUPS = ["retained", "entering", "exiting", "comparison_remaining"]
LABELS = {"retained": "Retained", "entering": "Entering", "exiting": "Exiting", "comparison_remaining": "Comparison"}
COLOURS = {"retained": "#E69F00", "entering": "#009E73", "exiting": "#E69F00", "comparison_remaining": "#777777"}
FACE = {"retained": "#E69F00", "entering": "#009E73", "exiting": "white", "comparison_remaining": "#777777"}
MARKERS = {"retained": "o", "entering": "^", "exiting": "o", "comparison_remaining": "D"}
PROFILE_VARIABLES = {
    "electric_heating": ("Electric heating", "% of homes", 100.0),
    "flats": ("Flats", "% of homes", 100.0),
    "built_after_1990": ("Built after 1990", "% of homes", 100.0),
    "epc_e_g": ("Low efficiency", "% of homes", 100.0),
    "private_renting": ("Private renting", "% of homes", 100.0),
    "lower_income": ("Lower-end income", "£ thousands / year", 0.001),
    "common_gas_increment": ("Gas cost increment", "£ / year", 1.0),
    "common_electricity_increment": ("Electricity cost increment", "£ / year", 1.0),
}
TABLE_VARIABLES = {
    "electric_heating": ("Electric heating (\\%)", 100, 1), "mains_gas_heating": ("Mains-gas heating (\\%)", 100, 1),
    "flats": ("Flats (\\%)", 100, 1), "built_after_1990": ("Built after 1990 (\\%)", 100, 1), "built_before_1930": ("Built before 1930 (\\%)", 100, 1),
    "epc_a_c": ("EPC A--C (\\%)", 100, 1), "epc_e_g": ("EPC E--G (\\%)", 100, 1), "owner_occupied": ("Owner occupied (\\%)", 100, 1),
    "private_renting": ("Private renting (\\%)", 100, 1), "social_renting": ("Social renting (\\%)", 100, 1), "home_size": ("Home size (m$^2$)", 1, 0),
    "average_income": ("Average income (\\pounds)", 1, 0), "lower_income": ("Lower-end income (\\pounds)", 1, 0),
    "common_gas_increment": ("Gas increment (\\pounds/yr)", 1, 0), "common_electricity_increment": ("Electricity increment (\\pounds/yr)", 1, 0),
    "official_fuel_poverty_2024": ("Official fuel poverty 2024 (\\%)", 100, 1), "reference_fpar": ("Reference FPaR (\\%)", 100, 1),
    "mean_p90_s0": ("Mean P90 burden, S0 (\\%)", 100, 1), "mean_p90_state": ("Mean P90 burden, state (\\%)", 100, 1), "core_property_count": ("Core properties per LSOA", 1, 0),
}
STATE_LABEL = {"electricity_3x": "Electricity ×3", "gas_3x": "Gas ×3"}


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def verified_run() -> tuple[Path, dict]:
    pointer = json.loads((LAYER / "canonical_run.json").read_text(encoding="utf-8"))
    run = LAYER / pointer["relative_path"]
    manifest = json.loads((run / "qa/run_manifest.json").read_text(encoding="utf-8"))
    if pointer["qa_status"] != "PASS" or sha(run / "qa/run_manifest.json") != pointer["run_manifest_sha256"]:
        raise RuntimeError("Transition run is not verified")
    if manifest["qa"]["FAIL"] or manifest["independent_validation"]["FAIL"]:
        raise RuntimeError("Transition run has failing checks")
    for rel, h in manifest["files"].items():
        if sha(run / rel) != h:
            raise RuntimeError(f"Analytical file changed: {rel}")
    return run, {"pointer": pointer, "manifest_sha256": sha(run / "qa/run_manifest.json"), "qa": manifest["qa"], "independent_validation": manifest["independent_validation"]}


def style() -> None:
    mpl.rcParams.update({"font.family": "Arial", "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7.6, "xtick.labelsize": 6.5,
                         "ytick.labelsize": 6.8, "legend.fontsize": 6.6, "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
                         "axes.linewidth": .55, "figure.facecolor": "white", "savefig.facecolor": "white", "hatch.linewidth": .5})


def panel_a(fig, counts: pd.DataFrame, box) -> None:
    ax = fig.add_axes(box)
    states = ["electricity_3x", "gas_3x"]
    offsets = {"electricity_3x": .19, "gas_3x": -.19}
    for i, city in enumerate(CITIES):
        y0 = 5 - i
        ax.axhline(y0, color="#EDEDED", lw=.6, zorder=0)
        for state in states:
            row = counts[(counts.scenario_id == state) & (counts.ladnm == city)].iloc[0]
            y = y0 + offsets[state]
            ax.barh(y, -row.exiting, height=.32, left=0, facecolor="white", edgecolor="#E69F00", hatch="/////", lw=.6, zorder=2)
            ax.barh(y, row.retained, height=.32, left=0, facecolor="#E69F00", edgecolor="white", lw=.3, zorder=2)
            ax.barh(y, row.entering, height=.32, left=row.retained, facecolor="#009E73", edgecolor="white", lw=.3, zorder=2)
            ax.plot([row.reference_hidden, row.reference_hidden], [y - .2, y + .2], color="#222222", lw=.9, zorder=4)
            ax.text(row.retained + row.entering + 1.2, y, f"{int(row.state_hidden)}", va="center", ha="left", fontsize=6, color="#333333")
            if row.exiting:
                ax.text(-row.exiting - 1.2, y, f"−{int(row.exiting)}", va="center", ha="right", fontsize=6, color="#8A5A00")
            ax.text(-19.2, y, "E" if state == "electricity_3x" else "G", va="center", ha="center", fontsize=5.6, color="#555555")
    ax.axvline(0, color="#444444", lw=.6, zorder=3)
    ax.set_yticks(np.arange(6), [SHORT[c] for c in CITIES[::-1]])
    ax.tick_params(axis="y", length=0, pad=16)
    ax.set_ylim(-.65, 5.65)
    ax.set_xlim(-21.5, 70)
    ax.set_xticks([-10, 0, 20, 40, 60], ["10", "0", "20", "40", "60"])
    ax.set_xlabel("Neighbourhoods (LSOAs)", labelpad=3)
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#888888")
    handles = [Patch(facecolor="#E69F00", edgecolor="white", label="Retained from reference"),
               Patch(facecolor="#009E73", edgecolor="white", label="Entering"),
               Patch(facecolor="white", edgecolor="#E69F00", hatch="/////", label="Exiting reference areas"),
               Line2D([], [], color="#222222", lw=.9, label="Reference hidden count")]
    ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.065, -.02), frameon=False, handlelength=1.3, handleheight=.9, borderaxespad=0, labelspacing=.35)
    ax.text(0, 1.025, "E electricity ×3    G gas ×3", transform=ax.transAxes, ha="left", va="bottom", fontsize=6, color="#555555")


def panel_scatter(fig, geom: pd.DataFrame, state: str, box, letter: str, show_ylabel: bool) -> None:
    ax = fig.add_axes(box)
    g = geom[geom.official_below_top_quarter.astype(bool)].copy()
    x = g.reference_fpar_ratio_to_cutoff.to_numpy()
    y = g[f"{state}_ratio_to_cutoff"].to_numpy()
    lab = g[f"{state}_transition_group"].to_numpy()
    other = ~np.isin(lab, ["retained", "entering", "exiting"])
    ax.scatter(x[other], y[other], s=4, color="#C8C8C8", edgecolor="none", zorder=1, rasterized=False)
    for group in ["retained", "exiting", "entering"]:
        m = lab == group
        ax.scatter(x[m], y[m], s=11 if group != "exiting" else 12, marker=MARKERS[group], facecolor=FACE[group], edgecolor=COLOURS[group],
                   linewidth=.6, zorder=3 if group != "entering" else 4)
    ax.axvline(1, color="#555555", lw=.6, ls="--", zorder=2)
    ax.axhline(1, color="#555555", lw=.6, ls="--", zorder=2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    lo, hi = .09, 7.6
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ticks = [.1, .25, .5, 1, 2, 4]
    names = ["0.1", "0.25", "0.5", "1", "2", "4"]
    ax.set_xticks(ticks, names)
    ax.set_yticks(ticks, names if show_ylabel else [])
    if (x < lo).any() or (x > hi).any() or (y < lo).any() or (y > hi).any():
        raise RuntimeError("Scatter points outside axis limits")
    ax.minorticks_off()
    ax.set_xlabel("Reference FPaR ÷ local cut-off", labelpad=2)
    if show_ylabel:
        ax.set_ylabel("State P90 burden ÷ local cut-off", labelpad=2)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color("#888888")
    ax.spines["bottom"].set_color("#888888")
    n = {k: int((lab == k).sum()) for k in ["retained", "entering", "exiting"]}
    ax.text(.095, 7.0, f"Entering {n['entering']}", color="#009E73", fontsize=6.2, ha="left", va="top", fontweight="bold")
    ax.text(7.2, 7.0, f"Retained {n['retained']}", color="#B47700", fontsize=6.2, ha="right", va="top", fontweight="bold")
    ax.text(7.2, .097, f"Exiting {n['exiting']}", color="#B47700", fontsize=6.2, ha="right", va="bottom", fontweight="bold")
    case = CASE_STRESSES[state]
    symbol = DrawingArea(10, 9, 0, 0)
    marker = Line2D([5], [4.5], marker=case["marker"], linestyle="none",
                    markersize=case["marker_size"], markerfacecolor="#222222",
                    markeredgecolor="white", markeredgewidth=.75)
    marker.set_gid(f"stress-case-heading-{state}")
    symbol.add_artist(marker)
    heading = HPacker(
        children=[symbol, TextArea(STATE_LABEL[state],
                  textprops={"fontsize": 7.2, "fontweight": "bold"})],
        align="center", pad=0, sep=2,
    )
    ax.add_artist(AnnotationBbox(
        heading, (.5, 1), xycoords=ax.transAxes, xybox=(0, 4),
        boxcoords="offset points", box_alignment=(.5, 0),
        frameon=False, pad=0, annotation_clip=False,
    ))
    fig.text(box[0] - (.045 if show_ylabel else .03), box[1] + box[3] + .012, letter, fontsize=10, fontweight="bold", va="top")


def panel_b(fig, profiles: pd.DataFrame, box) -> None:
    left, bottom, width, height = box
    rows, cols = 2, 4
    hgap, vgap = .05, .12
    pw = (width - hgap * (cols - 1)) / cols
    ph = (height - vgap) / rows
    items = list(PROFILE_VARIABLES.items())
    for k, (var, (title, unit, scale)) in enumerate(items):
        r, c = divmod(k, cols)
        ax = fig.add_axes([left + c * (pw + hgap), bottom + (rows - 1 - r) * (ph + vgap), pw, ph])
        sub = profiles[profiles.variable == var].set_index("group")
        for i, group in enumerate(GROUPS):
            y = 3 - i
            ax.axhline(y, color="#EDEDED", lw=.6, zorder=0)
            row = sub.loc[group]
            lo, hi, mean = np.array([row.ci_low, row.ci_high, row["mean"]]) * scale
            ax.plot([lo, hi], [y, y], color=COLOURS[group], lw=.9, zorder=2)
            ax.scatter([mean], [y], s=16, marker=MARKERS[group], facecolor=FACE[group], edgecolor=COLOURS[group], linewidth=.7, zorder=3)
        ax.set_ylim(-.6, 3.6)
        ax.set_yticks(np.arange(4), [LABELS[g] for g in GROUPS[::-1]] if c == 0 else [])
        ax.tick_params(axis="y", length=0, pad=4)
        ax.set_title(title, pad=5, fontweight="bold")
        ax.set_xlabel(unit, labelpad=3)
        for side in ["top", "right", "left"]:
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#888888")
        low = 0.0
        high = float(sub.ci_high.max() * scale)
        ax.set_xlim(low, high * 1.08)
        ticks = mpl.ticker.MaxNLocator(3, min_n_ticks=3).tick_values(low, high * 1.08)
        ax.set_xticks(ticks[(ticks >= low) & (ticks <= high * 1.08)])
        ax.xaxis.set_major_formatter(mpl.ticker.StrMethodFormatter("{x:,.0f}"))


def render(run: Path, out_dir: Path) -> list[Path]:
    style()
    counts = pd.read_csv(run / "analytical/membership_transition_counts.csv")
    profiles = pd.read_csv(run / "analytical/transition_group_profiles.csv")
    profiles = profiles[profiles.scenario_id.eq("electricity_3x")]
    geom = pd.read_csv(run / "analytical/lsoa_reclassification_geometry.csv")
    fig = plt.figure(figsize=(7.2, 7.0), facecolor="white")
    fig.text(.012, .985, "a", fontsize=10, fontweight="bold", va="top")
    fig.text(.075, .985, "Retained, exiting and entering areas by city", fontsize=8, fontweight="bold", va="top")
    panel_a(fig, counts, [.115, .655, .375, .285])
    fig.text(.585, .985, "Exposure relative to the local upper-quarter cut-offs", fontsize=8, fontweight="bold", va="top")
    panel_scatter(fig, geom, "gas_3x", [.585, .665, .17, .255], "b", True)
    panel_scatter(fig, geom, "electricity_3x", [.80, .665, .17, .255], "c", False)
    fig.text(.012, .585, "d", fontsize=10, fontweight="bold", va="top")
    fig.text(.075, .585, "Housing, income and cost transmission of the electricity ×3 transition groups", fontsize=8, fontweight="bold", va="top")
    n = {g: int(profiles[(profiles.group == g) & (profiles.variable == "flats")].n_lsoa.iloc[0]) for g in GROUPS}
    handles = [Line2D([], [], marker=MARKERS[g], ls="", markerfacecolor=FACE[g], markeredgecolor=COLOURS[g], markersize=4.4, markeredgewidth=.7,
                      label=f"{LABELS[g]} ({n[g]:,})") for g in GROUPS]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.10, .562), ncol=4, frameon=False, handletextpad=.3, columnspacing=1.3)
    panel_b(fig, profiles, [.115, .06, .86, .40])
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for text in fig.findobj(mpl.text.Text):
        if text.get_visible() and text.get_text() and text.get_transform() != mpl.transforms.IdentityTransform():
            bb = text.get_window_extent(renderer)
            if bb.x0 < -2 or bb.x1 > fig.bbox.x1 + 2 or bb.y0 < -2 or bb.y1 > fig.bbox.y1 + 2:
                raise RuntimeError(f"Out-of-bounds figure text: {text.get_text()}")
    out_dir.mkdir(parents=True, exist_ok=True)
    files = []
    for suffix in ["svg", "pdf", "png", "tiff"]:
        target = out_dir / f"{STEM}.{suffix}"
        kwargs = {"dpi": 600 if suffix in {"png", "tiff"} else 300}
        if suffix == "tiff":
            kwargs["pil_kwargs"] = {"compression": "tiff_lzw"}
        fig.savefig(target, **kwargs)
        if suffix == "svg":
            svg_text = "\n".join(line.rstrip() for line in target.read_text(encoding="utf-8").splitlines()) + "\n"
            target.write_text(svg_text, encoding="utf-8")
        files.append(target)
    plt.close(fig)
    svg = (out_dir / f"{STEM}.svg").read_text(encoding="utf-8")
    for forbidden in ["P10", "Jaccard", "np.", "nan"]:
        if forbidden in svg:
            raise RuntimeError(f"Unexpected label in figure: {forbidden}")
    return files


def fmt(value: float, scale: float, decimals: int) -> str:
    v = value * scale
    return f"{v:,.{decimals}f}"


def latex_tables(run: Path) -> list[Path]:
    counts = pd.read_csv(run / "analytical/membership_transition_counts.csv")
    profiles = pd.read_csv(run / "analytical/transition_group_profiles.csv")
    outputs = []
    lines = [r"\begin{table}[!htbp]", r"\centering\footnotesize\setlength{\tabcolsep}{3.5pt}",
             r"\caption{Hidden-class membership transitions under electricity-only and gas-only threefold unit prices.}",
             r"\label{tab:supp-membership-transition-counts}", r"\begin{tabular}{llrrrrrr}", r"\toprule",
             r"Price condition & Area & Reference & State & Retained & Entering & Exiting & Jaccard \\", r"\midrule"]
    for state in ["electricity_3x", "gas_3x"]:
        sub = counts[counts.scenario_id.eq(state)]
        first = True
        for _, r in pd.concat([sub[sub.ladcd.ne("ALL")], sub[sub.ladcd.eq("ALL")]]).iterrows():
            label = STATE_LABEL[state].replace("×", r"$\times$") if first else ""
            first = False
            name = r.ladnm.replace(", City of", "")
            bold = r.ladcd == "ALL"
            cells = [label, (r"\textbf{" + name + "}") if bold else name, f"{int(r.reference_hidden)}", f"{int(r.state_hidden)}", f"{int(r.retained)}", f"{int(r.entering)}", f"{int(r.exiting)}", f"{r.jaccard_vs_reference:.3f}"]
            if bold:
                cells = [cells[0]] + [cells[1]] + [r"\textbf{" + c + "}" for c in cells[2:]]
            lines.append(" & ".join(cells) + r" \\")
        if state == "electricity_3x":
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\medskip\begin{minipage}{0.98\linewidth}\footnotesize\textit{Notes:} Reference is the fixed equal-weight S1--S3 FPaR hidden class (182 LSOAs). State is the hidden class obtained by reapplying the within-LAD upper-quarter rule and the unchanged official 2024 fuel-poverty boundary to single-state mean P90 burden, holding the other unit price and standing charges at S0. Retained areas are in both classes; entering areas are in the state class only; exiting areas are in the reference class only. Every entering area comes from the 1,131 below-both comparison group, and no exiting area remains in its local high-exposure quarter. Jaccard is retained divided by the union of the two classes. Source Data report the same decomposition for all fifteen declared price states.\end{minipage}",
              r"\end{table}"]
    path = TABLES / "hidden_membership_transition_counts.tex"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    outputs.append(path)

    pe = profiles[profiles.scenario_id.eq("electricity_3x")]
    lines = [r"\begin{table}[!htbp]", r"\centering\scriptsize\setlength{\tabcolsep}{2.5pt}",
             r"\caption{Pooled profiles of retained, entering, exiting and remaining comparison areas under electricity-only threefold unit prices.}",
             r"\label{tab:supp-membership-transition-profiles}", r"\resizebox{\linewidth}{!}{\begin{tabular}{lrrrr}", r"\toprule",
             r"Variable & Retained ($n=134$) & Entering ($n=83$) & Exiting ($n=48$) & Comparison ($n=1{,}048$) \\", r"\midrule"]
    for var, (label, scale, dec) in TABLE_VARIABLES.items():
        cells = [label]
        for group in GROUPS:
            r = pe[pe.group.eq(group) & pe.variable.eq(var)].iloc[0]
            cells.append(f"{fmt(r['mean'], scale, dec)} ({fmt(r.ci_low, scale, dec)}--{fmt(r.ci_high, scale, dec)})")
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}}",
              r"\medskip\begin{minipage}{0.98\linewidth}\footnotesize\textit{Notes:} Equal-LSOA means pooled across the six study areas, with 95\% intervals from 1,000 stratified whole-MSOA bootstrap draws within each local authority. Housing shares, home size and heating carrier are core-property summaries; the heating carrier is the EPC main-fuel price carrier, so electric heating includes direct and storage electric systems and is not a heat-pump indicator. Average and lower-end income are the fitted after-housing-cost mean and tenth percentile. Gas and electricity increments are common-reference Direct Debit structural-cost increments averaged equally over S1--S3 relative to S0, as in Article Fig.~6c. Comparison is the below-both reference group excluding the 83 entering areas. Profiles are descriptive associations among correlated conditions; the gas-only condition and all contrasts with intervals are in Source Data.\end{minipage}",
              r"\end{table}"]
    path = TABLES / "hidden_membership_transition_profiles.tex"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    outputs.append(path)
    return outputs


def tex_values(run: Path) -> tuple[Path, dict]:
    counts = pd.read_csv(run / "analytical/membership_transition_counts.csv").set_index(["scenario_id", "ladcd"])
    pe = pd.read_csv(run / "analytical/transition_group_profiles.csv")
    pe = pe[pe.scenario_id.eq("electricity_3x")].set_index(["group", "variable"])
    ce = pd.read_csv(run / "analytical/transition_group_contrasts.csv")
    ce = ce[ce.scenario_id.eq("electricity_3x")].set_index(["contrast", "variable"])

    def pct(group, var):
        return f"{100 * pe.loc[(group, var), 'mean']:.1f}"

    def pounds(group, var, scale=1.0, dec=0):
        return f"{pe.loc[(group, var), 'mean'] * scale:,.{dec}f}"

    values = {
        "ElecRetained": str(int(counts.loc[("electricity_3x", "ALL"), "retained"])), "ElecEntering": str(int(counts.loc[("electricity_3x", "ALL"), "entering"])),
        "ElecExiting": str(int(counts.loc[("electricity_3x", "ALL"), "exiting"])), "ElecHidden": str(int(counts.loc[("electricity_3x", "ALL"), "state_hidden"])),
        "GasRetained": str(int(counts.loc[("gas_3x", "ALL"), "retained"])), "GasEntering": str(int(counts.loc[("gas_3x", "ALL"), "entering"])),
        "GasExiting": str(int(counts.loc[("gas_3x", "ALL"), "exiting"])), "GasHidden": str(int(counts.loc[("gas_3x", "ALL"), "state_hidden"])),
        "ElecEnteringBirmingham": str(int(counts.loc[("electricity_3x", "E08000025"), "entering"])),
        "EnterElectricShare": pct("entering", "electric_heating"), "RetainElectricShare": pct("retained", "electric_heating"), "ExitElectricShare": pct("exiting", "electric_heating"),
        "CompElectricShare": pct("comparison_remaining", "electric_heating"),
        "EnterFlatShare": pct("entering", "flats"), "RetainFlatShare": pct("retained", "flats"), "ExitFlatShare": pct("exiting", "flats"),
        "EnterNewShare": pct("entering", "built_after_1990"), "RetainNewShare": pct("retained", "built_after_1990"), "ExitNewShare": pct("exiting", "built_after_1990"),
        "EnterEpcEG": pct("entering", "epc_e_g"), "RetainEpcEG": pct("retained", "epc_e_g"), "ExitEpcEG": pct("exiting", "epc_e_g"),
        "EnterEpcAC": pct("entering", "epc_a_c"), "ExitEpcAC": pct("exiting", "epc_a_c"),
        "EnterOwnerShare": pct("entering", "owner_occupied"), "ExitOwnerShare": pct("exiting", "owner_occupied"), "RetainOwnerShare": pct("retained", "owner_occupied"),
        "EnterSocialShare": pct("entering", "social_renting"), "RetainSocialShare": pct("retained", "social_renting"),
        "EnterPrivateShare": pct("entering", "private_renting"), "RetainPrivateShare": pct("retained", "private_renting"), "ExitPrivateShare": pct("exiting", "private_renting"),
        "EnterLowerIncome": pounds("entering", "lower_income"), "RetainLowerIncome": pounds("retained", "lower_income"), "ExitLowerIncome": pounds("exiting", "lower_income"),
        "CompLowerIncome": pounds("comparison_remaining", "lower_income"),
        "EnterAverageIncome": pounds("entering", "average_income"), "RetainAverageIncome": pounds("retained", "average_income"), "ExitAverageIncome": pounds("exiting", "average_income"),
        "EnterHomeSize": pounds("entering", "home_size"), "RetainHomeSize": pounds("retained", "home_size"), "ExitHomeSize": pounds("exiting", "home_size"),
        "EnterGasIncrement": pounds("entering", "common_gas_increment"), "RetainGasIncrement": pounds("retained", "common_gas_increment"), "ExitGasIncrement": pounds("exiting", "common_gas_increment"),
        "EnterElecIncrement": pounds("entering", "common_electricity_increment"), "RetainElecIncrement": pounds("retained", "common_electricity_increment"), "ExitElecIncrement": pounds("exiting", "common_electricity_increment"),
        "EnterMeanPninetyState": pct("entering", "mean_p90_state"), "EnterMeanPninetySzero": pct("entering", "mean_p90_s0"),
        "ExitMeanPninetyState": pct("exiting", "mean_p90_state"), "ExitMeanPninetySzero": pct("exiting", "mean_p90_s0"),
        "RetainMeanPninetyState": pct("retained", "mean_p90_state"),
        "EnterMinusRetainElectricLow": f"{100 * ce.loc[('entering_minus_retained', 'electric_heating'), 'ci_low']:.1f}",
        "EnterMinusRetainElectricHigh": f"{100 * ce.loc[('entering_minus_retained', 'electric_heating'), 'ci_high']:.1f}",
        "ExitMinusRetainLowerIncome": f"{ce.loc[('exiting_minus_retained', 'lower_income'), 'difference']:,.0f}",
        "ExitMinusRetainLowerIncomeLow": f"{ce.loc[('exiting_minus_retained', 'lower_income'), 'ci_low']:,.0f}",
        "ExitMinusRetainLowerIncomeHigh": f"{ce.loc[('exiting_minus_retained', 'lower_income'), 'ci_high']:,.0f}",
    }
    path = WRITING / "paper1/sections/membership_values.tex"
    text = "% Generated from independently validated hidden membership transition run 20260911_01.\n" + "\n".join(
        "\\newcommand{\\" + k + "}{" + v + "}" for k, v in values.items()) + "\n"
    path.write_text(text, encoding="utf-8")
    return path, values


def publish() -> None:
    run, record = verified_run()
    candidate = run / "publication_candidate"
    exports = render(run, candidate)
    outputs = []
    for p in exports:
        shutil.copy2(p, FIGURES / p.name)
        outputs.append(FIGURES / p.name)
    counts = pd.read_csv(run / "analytical/membership_transition_counts.csv")
    profiles = pd.read_csv(run / "analytical/transition_group_profiles.csv")
    geom = pd.read_csv(run / "analytical/lsoa_reclassification_geometry.csv")
    panel = {
        "fig_05a_membership_transition_counts.csv": counts[counts.scenario_id.isin(["electricity_3x", "gas_3x"])],
        "fig_05bc_reclassification_geometry.csv": geom[["lsoa21cd", "ladcd", "ladnm", "reference_group", "official_below_top_quarter", "reference_fpar_ratio_to_cutoff",
                                                       "gas_3x_ratio_to_cutoff", "gas_3x_transition_group", "electricity_3x_ratio_to_cutoff", "electricity_3x_transition_group"]],
        "fig_05d_transition_group_profiles.csv": profiles[profiles.scenario_id.eq("electricity_3x") & profiles.variable.isin(PROFILE_VARIABLES)],
    }
    for name, frame in panel.items():
        frame.to_csv(PANEL_SOURCE / name, index=False, float_format="%.15g")
        outputs.append(PANEL_SOURCE / name)
    for name in ["membership_transition_counts", "transition_group_profiles", "transition_group_contrasts", "lsoa_transition_labels", "lsoa_reclassification_geometry"]:
        target = SI_SOURCE / f"hidden_membership_{name}.csv"
        shutil.copyfile(run / f"analytical/{name}.csv", target)
        outputs.append(target)
    outputs += latex_tables(run)
    values_path, values = tex_values(run)
    outputs.append(values_path)
    shutil.copy2(run / "qa/production_qa.csv", FIGURES / "hidden_membership_transition_qa.csv")
    shutil.copy2(run / "qa/independent_validation.csv", FIGURES / "hidden_membership_transition_independent_validation.csv")
    manifest = {"analysis": record, "source_run": str(run.relative_to(ROOT)), "generator": "scripts/generate_paper1_hidden_membership_transition.py",
                "generator_sha256": sha(Path(__file__)), "display": "main Figure 6 (fig_05_hidden_membership_transition); Supplementary Tables in section 8",
                "case_symbols": CASE_STRESSES,
                "outputs": {str(p.relative_to(WRITING)).replace("\\", "/"): {"sha256": sha(p), "bytes": p.stat().st_size} for p in outputs},
                "figure_qa": {"all_nonempty": all(p.stat().st_size > 0 for p in outputs), "all_under_50MB": all(p.stat().st_size < 50 * 1024 ** 2 for p in outputs)},
                "values": values,
                "interpretation": "Single-state P90 classes are distinct estimands from reference FPaR. Entering and exiting describe classification changes at a within-LAD percentile boundary under deterministic price conditions, not forecasts, intervention effects or realised hardship."}
    assert all(manifest["figure_qa"].values())
    (FIGURES / "hidden_membership_transition_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(values, indent=2))
    print("Published Figure 6, Source Data, Supplementary tables and manuscript values.", flush=True)


def publish_figure_only() -> None:
    """Refresh artwork and its provenance without writing analytical outputs."""
    run, record = verified_run()
    manifest_path = FIGURES / "hidden_membership_transition_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    exports = render(run, FIGURES)
    manifest.update({
        "analysis": record,
        "generator_sha256": sha(Path(__file__)),
        "display": "main Figure 6 (fig_05_hidden_membership_transition); Supplementary Tables in section 8",
        "case_symbols": CASE_STRESSES,
    })
    for rel in manifest["outputs"]:
        p = WRITING / rel
        manifest["outputs"][rel] = {"sha256": sha(p), "bytes": p.stat().st_size}
    manifest["figure_qa"] = {
        "all_nonempty": all(p.stat().st_size > 0 for p in exports),
        "all_under_50MB": all(p.stat().st_size < 50 * 1024 ** 2 for p in exports),
    }
    if not all(manifest["figure_qa"].values()):
        raise RuntimeError("Figure export checks failed")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("Published Figure 6 artwork and manifest; existing Source Data, tables and values retained.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure-only", action="store_true",
                        help="Refresh artwork and manifest, retaining existing data, tables and values.")
    args = parser.parse_args()
    if args.figure_only:
        publish_figure_only()
    else:
        publish()
