"""Clean EDA graphics for the final report.

    python src/make_report_assets.py

Reads the v2 cohort and writes four small charts to
reports/report/assets/, styled to match the report.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import COHORT_PATH, ROOT

OUT = ROOT / "reports" / "report" / "assets"
OUT.mkdir(parents=True, exist_ok=True)

INK = "#1B2A41"
ACCENT = "#E76F51"
TEAL = "#2A9D8F"
GRAY = "#8D99AE"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": "#C9CED6",
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "font.size": 9.5,
    }
)


def target_balance(df: pd.DataFrame) -> None:
    counts = df["target"].value_counts().sort_index()  # 0, 1
    labels = ["No 30-day readmission\n(NO or >30)", "Readmission <30 days"]
    colors = [GRAY, ACCENT]

    fig, ax = plt.subplots(figsize=(7.0, 2.35))
    bars = ax.barh(labels, counts.values, color=colors, height=0.55)
    for bar, n in zip(bars, counts.values):
        ax.text(
            bar.get_width() + 1200,
            bar.get_y() + bar.get_height() / 2,
            f"{n:,}  ({n / len(df) * 100:.2f}%)",
            va="center",
            fontsize=10,
            fontweight="bold" if n == counts.min() else "normal",
        )
    ax.set_xlim(0, 108000)
    ax.set_xlabel("Admissions")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "eda_target.png", dpi=220)
    plt.close(fig)


def by_inpatient(df: pd.DataFrame) -> None:
    bins = [-1, 0, 1, 2, 100]
    labels = ["0", "1", "2", "3+"]
    group = pd.cut(df["number_inpatient"], bins=bins, labels=labels)
    stats = df.groupby(group, observed=True)["target"].agg(["size", "mean"])

    fig, ax = plt.subplots(figsize=(7.0, 3.3))
    colors = [ACCENT if g == "0" else INK for g in stats.index]
    bars = ax.bar(stats.index, stats["mean"] * 100, color=colors, width=0.55)
    for bar, (_, row) in zip(bars, stats.iterrows()):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.6,
            f"{row['mean'] * 100:.1f}%",
            ha="center",
            va="bottom",
            fontsize=10.5,
            fontweight="bold",
        )
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            0.7,
            f"n={int(row['size']):,}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color="white" if bar.get_height() > 8 else GRAY,
        )
    ax.set_ylim(0, 31)
    ax.set_xlabel("Previous inpatient visits")
    ax.set_ylabel("Readmission rate (%)")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "eda_inpatient.png", dpi=220)
    plt.close(fig)


def by_discharge(df: pd.DataFrame) -> None:
    counts = df["discharge_disposition_id"].value_counts()
    keep = counts[counts >= 100].index
    sub = df[df["discharge_disposition_id"].isin(keep)]
    stats = (
        sub.groupby("discharge_disposition_id")["target"]
        .agg(["size", "mean"])
        .sort_values("mean", ascending=True)
    )

    fig, ax = plt.subplots(figsize=(7.0, 3.9))
    colors = [ACCENT if i == len(stats) - 1 else INK for i in range(len(stats))]
    bars = ax.barh(
        [str(i) for i in stats.index], stats["mean"] * 100, color=colors, height=0.62
    )
    for bar, (_, row) in zip(bars, stats.iterrows()):
        ax.text(
            bar.get_width() + 0.4,
            bar.get_y() + bar.get_height() / 2,
            f"{row['mean'] * 100:.1f}%   n={int(row['size']):,}",
            va="center",
            fontsize=8.5,
        )
    ax.set_xlim(0, 42)
    ax.set_xlabel("Readmission rate (%)")
    ax.set_ylabel("Discharge disposition code")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "eda_discharge.png", dpi=220)
    plt.close(fig)


def first_vs_repeat(df: pd.DataFrame) -> None:
    stats = df.groupby("is_first_encounter")["target"].agg(["size", "mean"])
    labels = ["First admission", "Repeat admission"]
    values = [stats.loc[1, "mean"] * 100, stats.loc[0, "mean"] * 100]

    fig, ax = plt.subplots(figsize=(4.8, 2.35))
    bars = ax.bar(labels, values, color=[TEAL, ACCENT], width=0.5)
    for bar, v, n in zip(bars, values, [stats.loc[1, "size"], stats.loc[0, "size"]]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            v + 0.5,
            f"{v:.1f}%",
            ha="center",
            fontsize=11,
            fontweight="bold",
        )
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            0.8,
            f"n={int(n):,}",
            ha="center",
            fontsize=8.5,
            color="white",
        )
    ax.set_ylim(0, 21)
    ax.set_ylabel("Readmission rate (%)")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "eda_first_repeat.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    df = pd.read_parquet(COHORT_PATH)
    target_balance(df)
    by_inpatient(df)
    by_discharge(df)
    first_vs_repeat(df)
    for path in sorted(OUT.glob("eda_*.png")):
        print(path)
