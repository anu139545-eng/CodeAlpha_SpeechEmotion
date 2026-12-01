
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid", context="talk")

# Load model comparison
results = pd.read_csv(
    OUTPUT_DIR / "model_comparison.csv"
)

# 1. Model Accuracy Comparison
plt.figure(figsize=(10, 6))

ax = sns.barplot(
    data=results,
    x="Model",
    y="Accuracy"
)

plt.title("EmotionSense AI - Model Accuracy Comparison")
plt.ylabel("Accuracy")
plt.xlabel("Machine Learning Models")
plt.ylim(0, 1)

for container in ax.containers:
    ax.bar_label(
        container,
        fmt="%.2f",
        padding=4
    )

plt.tight_layout()
plt.savefig(
    OUTPUT_DIR / "accuracy_comparison.png",
    dpi=300
)
plt.close()


# 2. Precision, Recall and F1 Comparison
metrics = results.melt(
    id_vars="Model",
    value_vars=["Precision", "Recall", "Macro_F1"],
    var_name="Metric",
    value_name="Score"
)

plt.figure(figsize=(12, 7))

sns.barplot(
    data=metrics,
    x="Model",
    y="Score",
    hue="Metric"
)

plt.title("EmotionSense AI - Performance Metrics")
plt.ylabel("Score")
plt.ylim(0, 1)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "performance_metrics.png",
    dpi=300
)
plt.close()


# 3. Confusion Matrix Heatmap
cm = pd.read_csv(
    OUTPUT_DIR / "confusion_matrix.csv",
    index_col=0
)

plt.figure(figsize=(11, 9))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    linewidths=0.5,
    xticklabels=True,
    yticklabels=True
)

plt.title("EmotionSense AI - Confusion Matrix")
plt.xlabel("Predicted Emotion")
plt.ylabel("Actual Emotion")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "confusion_matrix_heatmap.png",
    dpi=300
)
plt.close()


# 4. Emotion-wise Performance
report = pd.read_csv(
    OUTPUT_DIR / "test_predictions.csv"
)

from sklearn.metrics import classification_report

emotion_metrics = classification_report(
    report["actual"],
    report["predicted"],
    output_dict=True,
    zero_division=0
)

emotion_df = pd.DataFrame(emotion_metrics).T

emotion_df = emotion_df.drop(
    ["accuracy", "macro avg", "weighted avg"],
    errors="ignore"
)

emotion_df = emotion_df[
    ["precision", "recall", "f1-score"]
]

plt.figure(figsize=(12, 7))

sns.heatmap(
    emotion_df,
    annot=True,
    fmt=".2f",
    cmap="YlGnBu",
    vmin=0,
    vmax=1
)

plt.title("Emotion-wise Classification Performance")
plt.xlabel("Performance Metrics")
plt.ylabel("Emotion Categories")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "emotion_wise_performance.png",
    dpi=300
)
plt.close()


print("\n========== VISUALIZATION COMPLETE ==========")
print("1. accuracy_comparison.png")
print("2. performance_metrics.png")
print("3. confusion_matrix_heatmap.png")
print("4. emotion_wise_performance.png")
print("\nAll charts saved inside outputs folder!")
