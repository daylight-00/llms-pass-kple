"""Generate Supplementary Figure 3 from the eleven High-group score series.

Run from 2_analyze after computing the subject-level scores. The figure compares
2024 with the 2019–2023 mean. The year contrast alone cannot establish whether
pretraining data included exam items.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

# ---------- paths ----------
MODEL_INFO = "../0_data/model_info.csv"
SUBJECTS_DIR = ".subjects"
OUT_DIR = ".contamination"
os.makedirs(OUT_DIR, exist_ok=True)

YEARS = [2019, 2020, 2021, 2022, 2023, 2024]

# Human scaled-percentage score per year (KHPLEI, percentage points)
HUMAN_SCALED_SCORE = {
    2019: 75.3, 2020: 74.5, 2021: 70.3,
    2022: 70.9, 2023: 73.5, 2024: 71.2,
}

# ---------- load High-group model list ----------
info = pd.read_csv(MODEL_INFO, index_col=0)
high_models = info.index[info["High"].eq(True)].tolist()
if len(set(high_models)) != 11 or len(high_models) != 11:
    raise ValueError("Expected 11 distinct High-group models")
print(f"High group ({len(high_models)} models):")
for m in high_models:
    print(f"  - {m}")

# ---------- load per-year accuracy for each High model, each language ----------
def load_yearly(model: str, lang: str) -> pd.Series:
    path = os.path.join(SUBJECTS_DIR, f"{model} [{lang}]", "analysis_60.csv")
    df = pd.read_csv(path)
    if sorted(df["year"].tolist()) != YEARS or not df["rate"].between(0, 100).all():
        raise ValueError(f"Missing, repeated or invalid annual result in {path}")
    return df.set_index("year")["rate"].rename(model)

records = {"eng": [], "kor": []}
for lang in ("eng", "kor"):
    for m in high_models:
        records[lang].append(load_yearly(m, lang))
acc = {lang: pd.concat(records[lang], axis=1).reindex(YEARS) for lang in ("eng", "kor")}

# Group statistics per year
group_mean = {lang: acc[lang].mean(axis=1) for lang in ("eng", "kor")}
group_std = {lang: acc[lang].std(axis=1) for lang in ("eng", "kor")}

# Print summary
for lang in ("eng", "kor"):
    print(f"\n{lang.upper()} group mean per year:")
    for y in YEARS:
        print(f"  {y}: {group_mean[lang][y]:5.2f}  (SD {group_std[lang][y]:4.2f})")

def difference(values):
    return values.loc[2024] - values.loc[2019:2023].mean()


deltas = {lang: difference(series) for lang, series in group_mean.items()}
deltas["human"] = difference(pd.Series(HUMAN_SCALED_SCORE))
for group, delta in deltas.items():
    print(f"{group}: 2024 minus 2019–2023 mean = {delta:+.2f} pp")


# ---------- plot ----------
fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6),
                         gridspec_kw={"width_ratios": [3, 3, 2]})

PANEL_TITLES = {"eng": "(a) English exam", "kor": "(b) Korean exam"}
IMAGE_PDF_YEAR = 2024

for ax, lang in zip(axes[:2], ("eng", "kor")):
    # Shade the 2024 column to mark image-only PDF
    ax.axvspan(IMAGE_PDF_YEAR - 0.4, IMAGE_PDF_YEAR + 0.4,
               color="0.88", alpha=0.7, zorder=0)

    # Individual model lines
    for m in high_models:
        ax.plot(YEARS, acc[lang][m].values,
                color="0.55", linewidth=0.8, marker="o", markersize=2.5,
                alpha=0.5, zorder=2)

    # Group mean ± SD shaded band
    mean = group_mean[lang].values
    sd = group_std[lang].values
    ax.fill_between(YEARS, mean - sd, mean + sd,
                    color="C0", alpha=0.18, zorder=3,
                    label="High-group mean $\\pm$ SD")
    ax.plot(YEARS, mean, color="C0", linewidth=2.4, marker="o",
            markersize=6, zorder=4, label="High-group mean")

    # Human scaled-score reference
    human_y = [HUMAN_SCALED_SCORE[y] for y in YEARS]
    ax.plot(YEARS, human_y, color="C3", linewidth=1.4, linestyle="--",
            marker="s", markersize=4, alpha=0.9, zorder=3,
            label="Human (scaled %)")

    # Pass threshold
    ax.axhline(60, color="0.3", linewidth=0.7, linestyle=":", zorder=1)
    ax.text(2019.05, 60.4, "pass threshold (60%)", fontsize=7, color="0.3",
            ha="left", va="bottom")

    # Cosmetics
    ax.set_title(PANEL_TITLES[lang], loc="left", fontsize=11)
    ax.set_xlabel("KPLE exam year")
    ax.set_xticks(YEARS)
    ax.set_xticklabels([str(y) for y in YEARS])
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.set_ylim(55, 95)

    # 2024 image-only PDF marker
    ax.text(IMAGE_PDF_YEAR, 94.2, "image-only\nPDF",
            fontsize=7.5, color="0.3", ha="center", va="top")

    # Delta annotation (inset box)
    delta_lang = deltas[lang]
    delta_human = deltas["human"]
    box_text = (
        f"$\\Delta$(2024 $-$ 2019–23)\n"
        f"High group: {delta_lang:+.2f}\n"
        f"Human:        {delta_human:+.2f}"
    )
    ax.text(0.97, 0.04, box_text,
            transform=ax.transAxes, fontsize=8.5, color="0.15",
            ha="right", va="bottom",
            bbox=dict(boxstyle="round,pad=0.35",
                      facecolor="white", edgecolor="0.6",
                      linewidth=0.8, alpha=0.95))

axes[0].set_ylabel("Overall accuracy (%)")
axes[1].tick_params(labelleft=False)
axes[1].set_ylim(axes[0].get_ylim())

# ----- Panel (c): Δ comparison bar chart -----
axc = axes[2]
labels = ["High\n(English)", "High\n(Korean)", "Human"]
values = [deltas["eng"], deltas["kor"], deltas["human"]]
colors = ["C0", "C0", "C3"]
hatches = ["", "//", ""]
bars = axc.bar(labels, values, color=colors,
               edgecolor="white", linewidth=0.5)
# differentiate the two LLM bars
for b, h in zip(bars, hatches):
    if h:
        b.set_hatch(h)
        b.set_edgecolor("white")
axc.axhline(0, color="0.4", linewidth=0.8)
axc.set_title("(c) $\\Delta$(2024 $-$ mean 2019–23)", loc="left", fontsize=11)
axc.set_ylabel("Accuracy difference (pp)")
axc.grid(axis="y", linestyle=":", alpha=0.5)

# Annotate each bar with its numeric value
for b, v in zip(bars, values):
    y_off = -0.18 if v < 0 else 0.18
    va = "top" if v < 0 else "bottom"
    axc.text(b.get_x() + b.get_width() / 2, v + y_off,
             f"{v:+.2f}", ha="center", va=va, fontsize=9, color="0.15")

# Visual margin
ymin = min(values) - 1.0
ymax = max(0, max(values)) + 1.0
axc.set_ylim(ymin, ymax)

# Shared legend for panels (a) and (b)
legend_handles = [
    Line2D([0], [0], color="0.55", linewidth=0.8, marker="o", markersize=3,
           alpha=0.7, label="Individual High-group models (n=11)"),
    Line2D([0], [0], color="C0", linewidth=2.4, marker="o", markersize=6,
           label="High-group mean"),
    Patch(facecolor="C0", alpha=0.18, label="High-group mean $\\pm$ SD"),
    Line2D([0], [0], color="C3", linewidth=1.4, linestyle="--", marker="s",
           markersize=4, label="Human (scaled %)"),
    Patch(facecolor="0.88", alpha=0.7, label="2024: image-only PDF (low contamination risk)"),
]
fig.legend(handles=legend_handles, loc="upper center",
           bbox_to_anchor=(0.5, 1.04), ncol=5, frameon=False, fontsize=8.5)

plt.tight_layout(rect=(0, 0, 1, 0.97))

out_pdf = os.path.join(OUT_DIR, "annual_high.pdf")
out_png = os.path.join(OUT_DIR, "annual_high.png")
plt.savefig(out_pdf, bbox_inches="tight")
plt.savefig(out_png, bbox_inches="tight", dpi=150)
print(f"\nSaved: {out_pdf}")
print(f"Saved: {out_png}")
