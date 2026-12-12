"""Classify the narrative sample with the keyword baseline, then build tables, figures and metrics.

Usage: python -m wearables.analyze
Uses LLM labels (data/processed/labels_llm.csv) for the text findings when they exist,
otherwise the keyword baseline, and says which one in metrics.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from . import keywords  # noqa: E402
from .config import ADHESION_PROBLEM_CODES, FACTORS, GROUPS, LABELS  # noqa: E402

# Categorical slots 1-5 of the reference palette, fixed per group (never by rank).
COLORS = {"cgm_rx": "#257de0", "cgm_otc": "#f47230", "patch_pump": "#00b894",
          "tubed_pump": "#f2a600", "ecg_patch": "#ee7fac"}
TEXT, MUTED, GRID = "#191919", "#666666", "#e5e5e5"
NAMES = {g: v["label"] for g, v in GROUPS.items()}
SKIN_LABELS = ["skin_irritation", "blister_or_wound", "site_infection", "allergic_reaction", "removal_injury"]


def keyword_labels(reports: pd.DataFrame) -> pd.DataFrame:
    text = reports["narrative"].fillna("").where(reports["narrative"].fillna("") != "",
                                                 reports["mfr_narrative"].fillna(""))
    return pd.DataFrame({
        "mdr_report_key": reports["mdr_report_key"],
        "kw_label": text.map(keywords.classify),
        "kw_factors": text.map(lambda t: ";".join(keywords.factors(t))),
        "kw_failure_day": text.map(keywords.failure_day),
    })


def _style(ax, title: str, subtitle: str | None = None) -> None:
    ax.set_title(title, loc="left", fontsize=12, color=TEXT, fontweight="bold", pad=22 if subtitle else 8)
    if subtitle:
        ax.text(0, 1.02, subtitle, transform=ax.transAxes, fontsize=9, color=MUTED, va="bottom")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def analyze(processed: Path, reports_dir: Path) -> dict:
    figs = reports_dir / "figures"
    figs.mkdir(parents=True, exist_ok=True)

    yearly = pd.read_csv(processed / "yearly_counts.csv")
    problems = pd.read_csv(processed / "problem_codes.csv")
    patient = pd.read_csv(processed / "patient_problems.csv")
    events = pd.read_csv(processed / "event_types.csv")
    reports = pd.read_csv(processed / "reports_sample.csv", dtype={"mdr_report_key": str})

    kw = keyword_labels(reports)
    kw.to_csv(processed / "labels_keyword.csv", index=False)
    labels = reports.merge(kw, on="mdr_report_key")
    source = "keyword"
    llm_path = processed / "labels_llm.csv"
    if llm_path.exists():
        llm = pd.read_csv(llm_path, dtype={"mdr_report_key": str})
        labels = labels.merge(llm, on="mdr_report_key", how="left")
        if labels["llm_label"].notna().mean() > 0.9:
            source = "llm"
    prefix = "llm" if source == "llm" else "kw"
    lab_col, fac_col, day_col = (f"{prefix}_{x}" for x in ("label", "factors", "failure_day"))

    groups = [g for g in GROUPS if g in set(yearly["group"])]
    metrics: dict = {"label_source": source, "groups": {}, "notes": [
        "MAUDE reports cannot be used to estimate event rates or compare rates between devices (FDA).",
        "Shares below describe the mix of reports within each device group, not how often problems happen.",
        "2026 covers reports received through 30 November.",
    ]}

    # ---- structured (all reports) ----
    totals = yearly.groupby("group")[["all_reports", "adhesion_coded", "skin_coded", "text_candidates"]].sum()
    ev = events.pivot_table(index="group", columns="event_type", values="count", aggfunc="sum").fillna(0)
    for g in groups:
        t = totals.loc[g]
        top = problems[problems.group == g].nlargest(5, "count")
        skin_top = patient[(patient.group == g) & patient.is_skin].nlargest(5, "count")
        metrics["groups"][g] = {
            "label": NAMES[g],
            "reports_2019_2026": int(t.all_reports),
            "adhesion_coded": int(t.adhesion_coded),
            "adhesion_coded_pct": round(100 * t.adhesion_coded / t.all_reports, 1) if t.all_reports else None,
            "skin_coded": int(t.skin_coded),
            "skin_coded_pct": round(100 * t.skin_coded / t.all_reports, 1) if t.all_reports else None,
            "injury_pct": round(100 * ev.loc[g].get("Injury", 0) / ev.loc[g].sum(), 1) if g in ev.index else None,
            "top_problem_codes": dict(zip(top.problem, top["count"].astype(int), strict=True)),
            "top_skin_patient_problems": dict(zip(skin_top.problem, skin_top["count"].astype(int), strict=True)),
        }

    # Figure 1: share of reports coded for adhesion or skin findings
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    order = sorted(groups, key=lambda g: metrics["groups"][g]["adhesion_coded_pct"] or 0)
    for ax, key, title in [(axes[0], "adhesion_coded_pct", "Coded as detachment or failure to bond"),
                           (axes[1], "skin_coded_pct", "Patient problem coded as a skin finding")]:
        vals = [metrics["groups"][g][key] or 0 for g in order]
        ax.barh([NAMES[g] for g in order], vals, color=[COLORS[g] for g in order], height=0.6)
        for i, v in enumerate(vals):
            ax.text(v + max(vals) * 0.02, i, f"{v:.1f}%", va="center", fontsize=9, color=TEXT)
        ax.set_xlim(0, max(vals) * 1.25 or 1)
        _style(ax, title)
        ax.set_xlabel("% of the group's reports, 2019–Nov 2026", fontsize=9, color=MUTED)
    fig.tight_layout()
    fig.savefig(figs / "01_coded_shares.png", dpi=160)
    plt.close(fig)

    # Figure 2: adhesion-coded reports per year (counts, not rates)
    fig, ax = plt.subplots(figsize=(8, 3.8))
    import math

    ends = []
    for g in groups:
        d = yearly[yearly.group == g]
        ax.plot(d.year, d.adhesion_coded, color=COLORS[g], linewidth=2, marker="o", markersize=4)
        ends.append((math.log10(max(d.iloc[-1].adhesion_coded, 1)), g, d.iloc[-1]))
    # Direct end labels, nudged apart (in log units) so they never overlap.
    ends.sort()
    placed: list[float] = []
    for pos, g, last in ends:
        if placed and pos - placed[-1] < 0.18:
            pos = placed[-1] + 0.18
        placed.append(pos)
        ax.annotate(NAMES[g], (last.year, last.adhesion_coded), xytext=(last.year + 0.12, 10 ** pos),
                    textcoords="data", fontsize=8, color=TEXT, va="center")
    ax.set_yscale("symlog", linthresh=10)
    ax.set_xlim(2018.7, 2027.9)
    ax.set_xticks(range(2019, 2027))
    _style(ax, "Reports coded as detachment or failure to bond, by year received",
           "Counts of reports, not rates; log scale. 2026 is partial (through 30 Nov).")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(figs / "02_adhesion_by_year.png", dpi=160)
    plt.close(fig)

    # ---- text sample ----
    labels["_label"] = labels[lab_col].fillna("not_adhesive_related")
    mix = pd.crosstab(labels["group"], labels["_label"], normalize="index").reindex(columns=list(LABELS), fill_value=0) * 100
    counts = labels.groupby("group").size()
    relevant = labels[labels["_label"] != "not_adhesive_related"]
    for g in groups:
        if g not in mix.index:
            continue
        grp_rel = relevant[relevant.group == g]
        det = grp_rel[grp_rel["_label"] == "early_detachment"]
        fac = {f: round(100 * det[fac_col].fillna("").str.contains(f).mean(), 1) if len(det) else None for f in FACTORS}
        days = pd.to_numeric(det[day_col], errors="coerce").dropna()
        metrics["groups"][g]["text_sample"] = {
            "n_sampled": int(counts.get(g, 0)),
            "label_pct": {k: round(v, 1) for k, v in mix.loc[g].items()},
            "skin_outcome_pct_of_relevant": round(100 * grp_rel["_label"].isin(SKIN_LABELS).mean(), 1) if len(grp_rel) else None,
            "detachment_factor_pct": fac,
            "detachment_failure_day_median": float(days.median()) if len(days) else None,
            "detachment_failure_day_n": int(len(days)),
        }

    # Figure 3: label mix in the narrative sample
    fig, ax = plt.subplots(figsize=(9, 3.8))
    shown = [g for g in order if g in mix.index]
    left = pd.Series(0.0, index=shown)
    label_colors = {"early_detachment": "#257de0", "skin_irritation": "#f47230", "blister_or_wound": "#ec4647",
                    "site_infection": "#008a17", "allergic_reaction": "#6a4ce2", "removal_injury": "#00b894", "not_adhesive_related": "#cccccc"}
    for lab in LABELS:
        vals = mix.loc[shown, lab]
        ax.barh([NAMES[g] for g in shown], vals, left=left, color=label_colors[lab], height=0.6,
                edgecolor="white", linewidth=2, label=lab.replace("_", " "))
        left += vals
    ax.set_xlim(0, 100)
    _style(ax, "What the sampled narratives describe",
           f"Adhesion/skin candidate reports, random sample per quarter; labels from the {source} classifier.")
    ax.set_xlabel("% of sampled reports in the group", fontsize=9, color=MUTED)
    ax.legend(ncol=3, fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    fig.tight_layout()
    fig.savefig(figs / "03_narrative_labels.png", dpi=160)
    plt.close(fig)

    # Figure 4: contributing factors among detachment narratives
    det_n = {g: int(((relevant.group == g) & (relevant["_label"] == "early_detachment")).sum()) for g in shown}
    for g in shown:
        metrics["groups"][g].setdefault("text_sample", {})["n_detachment"] = det_n[g]
    plot_groups = [g for g in shown if det_n[g] >= 20]   # too few reports make percentages meaningless
    fac_df = pd.DataFrame({g: metrics["groups"][g]["text_sample"]["detachment_factor_pct"] for g in plot_groups}).T
    if not fac_df.empty:
        fig, ax = plt.subplots(figsize=(9, 3.6))
        width = 0.8 / max(len(fac_df.index), 1)
        for i, g in enumerate(fac_df.index):
            xs = [j + i * width for j in range(len(FACTORS))]
            ax.bar(xs, fac_df.loc[g].fillna(0), width=width * 0.92, color=COLORS[g], label=f"{NAMES[g]} (n={det_n[g]})")
        ax.set_xticks([j + 0.4 - width / 2 for j in range(len(FACTORS))])
        ax.set_xticklabels([f.replace("_", " ") for f in FACTORS], fontsize=8)
        _style(ax, "Factors mentioned in early-detachment narratives",
               "% of the group's sampled detachment reports mentioning each factor; groups with fewer than 20 such reports omitted.")
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.grid(axis="x", visible=False)
        ax.legend(fontsize=8, frameon=False, ncol=3)
        fig.tight_layout()
        fig.savefig(figs / "04_detachment_factors.png", dpi=160)
        plt.close(fig)

    metrics["n_text_sample"] = int(len(labels))
    metrics["adhesion_problem_codes"] = ADHESION_PROBLEM_CODES
    (reports_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    labels.drop(columns=["_label"]).to_csv(processed / "reports_labeled.csv", index=False)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", type=Path, default=Path("data/processed"))
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    args = parser.parse_args()
    m = analyze(args.processed, args.reports)
    print(json.dumps({g: {k: v for k, v in d.items() if k.endswith("pct")} for g, d in m["groups"].items()}, indent=1))


if __name__ == "__main__":
    main()
