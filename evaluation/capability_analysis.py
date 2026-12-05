import json
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# =====================================
# SI RAX CAPABILITY-WISE ANALYSIS
# =====================================

BASE_DIR = Path(__file__).resolve().parent.parent

GROUND_TRUTH_FILE = BASE_DIR / "dataset" / "ground_truth.jsonl"

PREDICTION_FILE = (
    BASE_DIR / "model_testing" / "predictions"
    / "qwen3vl_4b_50_predictions.jsonl"
)

OUTPUT_DIR = BASE_DIR / "results" / "graphs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SUMMARY_FILE = OUTPUT_DIR / "capability_accuracy.csv"
GRAPH_FILE = OUTPUT_DIR / "capability_wise_accuracy.png"


# =====================================
# LOAD JSONL FILES
# =====================================

def load_jsonl(path):
    records = []

    with open(path, "r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                records.append(json.loads(line))

    return records


ground_truth = load_jsonl(GROUND_TRUTH_FILE)
predictions = load_jsonl(PREDICTION_FILE)

# Match using question_id
truth_map = {
    item["question_id"]: item
    for item in ground_truth
}


# =====================================
# COMBINE PREDICTIONS AND GROUND TRUTH
# =====================================

records = []

for prediction in predictions:

    question_id = prediction.get("question_id")

    if question_id not in truth_map:
        continue

    truth = truth_map[question_id]

    records.append({
        "question_id": question_id,
        "capability": truth.get("capability", "Unknown"),
        "ground_truth": truth.get("ground_truth"),
        "prediction": prediction.get("prediction", ""),
        "result": ""
    })


# =====================================
# CHECK ANSWERS
# =====================================

import re


def normalize_text(value):
    return " ".join(str(value).lower().strip().split())


def extract_number(value):
    match = re.search(r"-?\d+(?:\.\d+)?", str(value))

    if match:
        return float(match.group())

    return None


def is_correct(expected, predicted):

    if predicted is None or str(predicted).strip() == "":
        return False

    if isinstance(expected, (int, float)):
        number = extract_number(predicted)

        if number is None:
            return False

        return number == float(expected)

    return normalize_text(expected) == normalize_text(predicted)


for record in records:
    record["result"] = (
        "Correct"
        if is_correct(
            record["ground_truth"],
            record["prediction"]
        )
        else "Incorrect"
    )


# =====================================
# CAPABILITY-WISE STATISTICS
# =====================================

df = pd.DataFrame(records)

if df.empty:
    raise ValueError("No matching prediction records found.")

summary = (
    df.groupby("capability")
    .agg(
        total_questions=("question_id", "count"),
        correct=("result", lambda x: (x == "Correct").sum()),
        incorrect=("result", lambda x: (x == "Incorrect").sum())
    )
    .reset_index()
)

summary["accuracy"] = (
    summary["correct"] / summary["total_questions"] * 100
)

summary = summary.sort_values(
    by="accuracy",
    ascending=False
)

summary.to_csv(SUMMARY_FILE, index=False)


# =====================================
# PRINT RESULTS
# =====================================

print("\n========== SI RAX CAPABILITY ANALYSIS ==========")

for _, row in summary.iterrows():

    print(f"\nCapability: {row['capability']}")
    print(f"Total questions: {row['total_questions']}")
    print(f"Correct: {row['correct']}")
    print(f"Incorrect: {row['incorrect']}")
    print(f"Accuracy: {row['accuracy']:.2f}%")

print("\n================================================")


# =====================================
# CREATE PROFESSIONAL GRAPH
# =====================================

BG = "#F7F2FA"
PURPLE = "#8064B5"
PINK = "#E879A8"
DARK = "#24202A"
GREY = "#756D7C"
GRID = "#E9E1EF"

plt.rcParams["font.family"] = "DejaVu Sans"

fig, ax = plt.subplots(figsize=(12, 7))

fig.patch.set_facecolor(BG)
ax.set_facecolor("white")

colors = [
    PURPLE if i % 2 == 0 else PINK
    for i in range(len(summary))
]

bars = ax.bar(
    summary["capability"],
    summary["accuracy"],
    color=colors,
    width=0.55
)

ax.set_title(
    "SiRax | Capability-Wise Model Performance",
    fontsize=20,
    fontweight="bold",
    color=DARK,
    pad=25
)

ax.set_ylabel(
    "Accuracy (%)",
    fontsize=13,
    color=DARK
)

ax.set_xlabel(
    "Visual Capability",
    fontsize=13,
    color=DARK
)

ax.set_ylim(0, 115)

ax.grid(
    axis="y",
    color=GRID,
    linewidth=1
)

ax.set_axisbelow(True)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["left"].set_color(GRID)
ax.spines["bottom"].set_color(GRID)

plt.xticks(
    rotation=15,
    ha="right",
    fontsize=10
)

for bar, (_, row) in zip(bars, summary.iterrows()):

    height = bar.get_height()

    ax.text(
        bar.get_x() + bar.get_width() / 2,
        height + 2,
        f"{height:.1f}%\n({int(row['correct'])}/{int(row['total_questions'])})",
        ha="center",
        va="bottom",
        fontsize=11,
        fontweight="bold",
        color=DARK
    )

fig.text(
    0.5,
    0.015,
    "Qwen3-VL 4B | Evaluation based on 50 synthetic visual questions",
    ha="center",
    fontsize=10,
    color=GREY
)

plt.tight_layout(rect=[0, 0.05, 1, 0.95])

plt.savefig(
    GRAPH_FILE,
    dpi=300,
    bbox_inches="tight",
    facecolor=BG
)

plt.close()

print("\nCapability analysis completed!")
print(f"Summary CSV: {SUMMARY_FILE}")
print(f"Graph saved: {GRAPH_FILE}")