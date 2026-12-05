import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# ==========================================
# SI RAX - PREMIUM EVALUATION DASHBOARD
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

CSV_FILE = BASE_DIR / "evaluation" / "qwen3vl_4b_50_evaluation.csv"

OUTPUT_DIR = BASE_DIR / "results" / "graphs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "SiRax_Evaluation_Dashboard.png"


# ==========================================
# LOAD EVALUATION DATA
# ==========================================

df = pd.read_csv(CSV_FILE)

df["result"] = df["result"].astype(str).str.strip().str.lower()

correct = (df["result"] == "correct").sum()
incorrect = (df["result"] == "incorrect").sum()
total = correct + incorrect

if total == 0:
    raise ValueError("No valid evaluation records found.")

accuracy = correct / total * 100
error_rate = incorrect / total * 100


# ==========================================
# PREMIUM COLOUR PALETTE
# ==========================================

BG = "#F7F2FA"
WHITE = "#FFFFFF"

PINK = "#E879A8"
DARK_PINK = "#C94F87"
PURPLE = "#8064B5"
DEEP_PURPLE = "#594078"
LAVENDER = "#B9A2DB"

BLACK = "#24202A"
GREY = "#756D7C"
GRID = "#E9E1EF"


# ==========================================
# GLOBAL DESIGN
# ==========================================

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "text.color": BLACK,
    "axes.labelcolor": BLACK,
    "xtick.color": BLACK,
    "ytick.color": BLACK,
    "axes.titleweight": "bold"
})

fig = plt.figure(
    figsize=(16, 10),
    facecolor=BG
)


# ==========================================
# MAIN HEADING
# ==========================================

fig.text(
    0.5, 0.955,
    "SiRax | VISUAL AI MODEL EVALUATION",
    ha="center",
    fontsize=25,
    fontweight="bold",
    color=BLACK
)

fig.text(
    0.5, 0.916,
    "Qwen3-VL 4B  •  50 Synthetic Visual Questions",
    ha="center",
    fontsize=13,
    color=GREY
)

fig.text(
    0.5, 0.885,
    "MODEL PERFORMANCE ANALYSIS",
    ha="center",
    fontsize=10,
    fontweight="bold",
    color=PURPLE
)


# ==========================================
# GRAPH PANEL 1 - PIE CHART
# ==========================================

ax1 = fig.add_axes([0.055, 0.43, 0.40, 0.40])
ax1.set_facecolor(WHITE)

ax1.pie(
    [correct, incorrect],
    labels=["Correct", "Incorrect"],
    colors=[PURPLE, PINK],
    autopct="%1.1f%%",
    startangle=90,
    pctdistance=0.70,
    labeldistance=1.10,
    textprops={
        "fontsize": 12,
        "fontweight": "bold",
        "color": BLACK
    },
    wedgeprops={
        "edgecolor": WHITE,
        "linewidth": 4
    }
)

ax1.set_title(
    "01  |  OVERALL ACCURACY",
    fontsize=16,
    fontweight="bold",
    color=BLACK,
    pad=22
)


# ==========================================
# GRAPH PANEL 2 - BAR CHART
# ==========================================

ax2 = fig.add_axes([0.55, 0.48, 0.39, 0.31])
ax2.set_facecolor(WHITE)

bars = ax2.bar(
    ["Correct", "Incorrect"],
    [correct, incorrect],
    color=[PURPLE, PINK],
    width=0.52,
    edgecolor="white",
    linewidth=2
)

ax2.set_title(
    "02  |  ANSWER DISTRIBUTION",
    fontsize=16,
    fontweight="bold",
    color=BLACK,
    pad=20
)

ax2.set_ylabel(
    "Number of Questions",
    fontsize=11
)

ax2.set_ylim(0, max(correct, incorrect) * 1.28)

ax2.grid(
    axis="y",
    color=GRID,
    linewidth=1,
    alpha=0.9
)

ax2.set_axisbelow(True)

ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)
ax2.spines["left"].set_color(GRID)
ax2.spines["bottom"].set_color(GRID)

for bar in bars:
    height = bar.get_height()

    ax2.text(
        bar.get_x() + bar.get_width() / 2,
        height + 0.6,
        str(int(height)),
        ha="center",
        fontsize=15,
        fontweight="bold",
        color=BLACK
    )


# ==========================================
# GRAPH PANEL 3 - ACCURACY SUMMARY
# ==========================================

ax3 = fig.add_axes([0.13, 0.17, 0.74, 0.16])
ax3.set_facecolor(WHITE)

ax3.barh(
    ["Qwen3-VL 4B"],
    [accuracy],
    color=PURPLE,
    height=0.40
)

ax3.set_xlim(0, 100)

ax3.set_title(
    "03  |  MODEL ACCURACY SUMMARY",
    fontsize=16,
    fontweight="bold",
    color=BLACK,
    pad=17
)

ax3.set_xlabel(
    "Accuracy (%)",
    fontsize=11
)

ax3.text(
    min(accuracy + 1.5, 96),
    0,
    f"{accuracy:.1f}%",
    va="center",
    fontsize=15,
    fontweight="bold",
    color=DEEP_PURPLE
)

ax3.grid(
    axis="x",
    color=GRID,
    linewidth=1
)

ax3.set_axisbelow(True)

ax3.spines["top"].set_visible(False)
ax3.spines["right"].set_visible(False)
ax3.spines["left"].set_visible(False)
ax3.spines["bottom"].set_color(GRID)


# ==========================================
# SUMMARY FOOTER
# ==========================================

fig.text(
    0.5, 0.095,
    f"TOTAL QUESTIONS   {total}      |      "
    f"CORRECT   {correct}      |      "
    f"INCORRECT   {incorrect}",
    ha="center",
    fontsize=13,
    fontweight="bold",
    color=BLACK
)

fig.text(
    0.5, 0.060,
    f"OVERALL ACCURACY   {accuracy:.2f}%",
    ha="center",
    fontsize=15,
    fontweight="bold",
    color=DARK_PINK
)

fig.text(
    0.5, 0.025,
    "SiRax  •  Synthetic Image Reasoning and Analysis",
    ha="center",
    fontsize=10,
    color=GREY
)


# ==========================================
# SAVE HIGH-RESOLUTION DASHBOARD
# ==========================================

plt.savefig(
    OUTPUT_FILE,
    dpi=300,
    bbox_inches="tight",
    facecolor=BG,
    pad_inches=0.3
)

plt.close()

print("\n====================================")
print("SiRax PREMIUM DASHBOARD GENERATED")
print("====================================")
print(f"Total questions : {total}")
print(f"Correct         : {correct}")
print(f"Incorrect       : {incorrect}")
print(f"Accuracy        : {accuracy:.2f}%")
print("------------------------------------")
print(f"Saved to: {OUTPUT_FILE}")
print("====================================")