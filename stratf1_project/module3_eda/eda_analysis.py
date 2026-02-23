import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

PROCESSED_FILE = "data/processed_laps.csv"
OUTPUT_DIR = "outputs/eda"

# F1 Color palette for compounds
COMPOUND_COLORS = {
    "SOFT": "#E8002D",
    "MEDIUM": "#FFF200",
    "HARD": "#FFFFFF"
}

def setup():
    """Create output directory and set dark F1 theme."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    sns.set_theme(style="darkgrid")
    plt.rcParams.update({
        "figure.facecolor": "#1e1e1e",
        "axes.facecolor": "#2a2a2a",
        "axes.labelcolor": "white",
        "xtick.color": "white",
        "ytick.color": "white",
        "text.color": "white",
        "grid.color": "#444444",
        "figure.dpi": 150
    })


def load_data():
    if not os.path.exists(PROCESSED_FILE):
        raise FileNotFoundError("Processed data not found. Run preprocessing first.")
    return pd.read_csv(PROCESSED_FILE)


# ── Graph 1: Lap Time vs Tyre Age ──────────────────────────────────────────
def plot_laptime_vs_tyre_age(df):
    fig, ax = plt.subplots(figsize=(10, 5))
    for compound, color in COMPOUND_COLORS.items():
        subset = df[df["Compound"] == compound]
        if subset.empty:
            continue
        grouped = subset.groupby("TireAge")["LapTimeSeconds"].mean().reset_index()
        ax.plot(grouped["TireAge"], grouped["LapTimeSeconds"],
                label=compound, color=color, linewidth=2, marker="o", markersize=3)
    ax.set_title("Lap Time vs Tyre Age", fontsize=14, fontweight="bold", color="white")
    ax.set_xlabel("Tyre Age (Laps)")
    ax.set_ylabel("Avg Lap Time (seconds)")
    ax.legend(title="Compound", facecolor="#2a2a2a", labelcolor="white")
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "laptime_vs_tyre_age.png")
    plt.savefig(path, facecolor=fig.get_facecolor())
    plt.close()
    print(f"✅ Saved: {path}")


# ── Graph 2: Compound-wise Distribution (Box Plot) ─────────────────────────
def plot_compound_distribution(df):
    fig, ax = plt.subplots(figsize=(8, 5))
    compounds = ["SOFT", "MEDIUM", "HARD"]
    data_to_plot = [df[df["Compound"] == c]["LapTimeSeconds"].dropna() for c in compounds]
    colors = [COMPOUND_COLORS[c] for c in compounds]
    bp = ax.boxplot(data_to_plot, labels=compounds, patch_artist=True,
                    medianprops=dict(color="black", linewidth=2))
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.8)
    ax.set_title("Compound-wise Lap Time Distribution", fontsize=14, fontweight="bold", color="white")
    ax.set_xlabel("Tyre Compound")
    ax.set_ylabel("Lap Time (seconds)")
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "compound_distribution.png")
    plt.savefig(path, facecolor=fig.get_facecolor())
    plt.close()
    print(f"✅ Saved: {path}")


# ── Graph 3: Tyre Degradation Rate ─────────────────────────────────────────
def plot_degradation_rate(df):
    fig, ax = plt.subplots(figsize=(10, 5))
    for compound, color in COMPOUND_COLORS.items():
        subset = df[df["Compound"] == compound]
        if subset.empty:
            continue
        grouped = subset.groupby("TireAge")["LapTimeSeconds"].mean().reset_index()
        grouped["Degradation"] = grouped["LapTimeSeconds"].diff().fillna(0)
        grouped["DegradationCumulative"] = grouped["Degradation"].cumsum()
        ax.plot(grouped["TireAge"], grouped["DegradationCumulative"],
                label=compound, color=color, linewidth=2)
    ax.set_title("Cumulative Tyre Degradation per Compound", fontsize=14, fontweight="bold", color="white")
    ax.set_xlabel("Tyre Age (Laps)")
    ax.set_ylabel("Cumulative Time Lost (seconds)")
    ax.legend(title="Compound", facecolor="#2a2a2a", labelcolor="white")
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "degradation_rate.png")
    plt.savefig(path, facecolor=fig.get_facecolor())
    plt.close()
    print(f"✅ Saved: {path}")


# ── Graph 4: Track Temp vs Lap Time ────────────────────────────────────────
def plot_temp_vs_laptime(df):
    fig, ax = plt.subplots(figsize=(8, 5))
    for compound, color in COMPOUND_COLORS.items():
        subset = df[df["Compound"] == compound]
        if subset.empty:
            continue
        ax.scatter(subset["TrackTemp"], subset["LapTimeSeconds"],
                   label=compound, color=color, alpha=0.5, s=15)
    ax.set_title("Track Temperature vs Lap Time", fontsize=14, fontweight="bold", color="white")
    ax.set_xlabel("Track Temperature (°C)")
    ax.set_ylabel("Lap Time (seconds)")
    ax.legend(title="Compound", facecolor="#2a2a2a", labelcolor="white")
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "temp_vs_laptime.png")
    plt.savefig(path, facecolor=fig.get_facecolor())
    plt.close()
    print(f"✅ Saved: {path}")


# ── Graph 5: Heatmap — TyreAge x LapNumber ─────────────────────────────────
def plot_heatmap(df):
    fig, ax = plt.subplots(figsize=(12, 6))
    pivot = df.pivot_table(index="TireAge", columns="LapNumber",
                           values="LapTimeSeconds", aggfunc="mean")
    sns.heatmap(pivot, ax=ax, cmap="RdYlGn_r", linewidths=0,
                cbar_kws={"label": "Lap Time (s)"})
    ax.set_title("Lap Time Heatmap (Tyre Age × Lap Number)", fontsize=14, fontweight="bold", color="white")
    ax.set_xlabel("Lap Number")
    ax.set_ylabel("Tyre Age (Laps)")
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "heatmap_tyrerage_lapnumber.png")
    plt.savefig(path, facecolor=fig.get_facecolor())
    plt.close()
    print(f"✅ Saved: {path}")


# ── Graph 6: Pit Stop Window ────────────────────────────────────────────────
def plot_pit_window(df, degradation_threshold: float = 1.5):
    fig, ax = plt.subplots(figsize=(12, 5))
    grouped = df.groupby("LapNumber")["LapTimeSeconds"].mean().reset_index()
    grouped["RollingAvg"] = grouped["LapTimeSeconds"].rolling(window=3, center=True).mean()
    grouped["Degradation"] = grouped["LapTimeSeconds"].diff().fillna(0)
    pit_window = grouped[grouped["Degradation"] >= degradation_threshold]

    ax.plot(grouped["LapNumber"], grouped["LapTimeSeconds"],
            color="#00D2FF", linewidth=2, label="Avg Lap Time")
    ax.plot(grouped["LapNumber"], grouped["RollingAvg"],
            color="#FF8C00", linewidth=1.5, linestyle="--", label="Rolling Avg")

    if not pit_window.empty:
        ax.axvspan(pit_window["LapNumber"].min(), pit_window["LapNumber"].max(),
                   alpha=0.25, color="#E8002D",
                   label=f"⚠️ Pit Window (deg ≥ {degradation_threshold}s)")

    ax.set_title("Optimal Pit Stop Window", fontsize=14, fontweight="bold", color="white")
    ax.set_xlabel("Lap Number")
    ax.set_ylabel("Lap Time (seconds)")
    ax.legend(facecolor="#2a2a2a", labelcolor="white")
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "pit_window.png")
    plt.savefig(path, facecolor=fig.get_facecolor())
    plt.close()
    print(f"✅ Saved: {path}")


# ── Main Runner ─────────────────────────────────────────────────────────────
def run_eda():
    setup()
    df = load_data()

    print("\n📊 Running EDA — Strat-F1\n" + "─" * 40)
    print(f"  Total rows     : {len(df)}")
    print(f"  Compounds      : {df['Compound'].unique().tolist()}")
    print(f"  Lap range      : {df['LapNumber'].min()} → {df['LapNumber'].max()}")
    print(f"  Tyre age range : {df['TireAge'].min()} → {df['TireAge'].max()} laps")
    print("─" * 40 + "\n")

    plot_laptime_vs_tyre_age(df)
    plot_compound_distribution(df)
    plot_degradation_rate(df)
    plot_temp_vs_laptime(df)
    plot_heatmap(df)
    plot_pit_window(df)

    print("\n✅ All 6 EDA graphs saved to:", OUTPUT_DIR)
    return {
        "message": "EDA completed successfully",
        "graphs_saved": 6,
        "output_dir": OUTPUT_DIR
    }


