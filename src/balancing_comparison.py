
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

results_dir = "results/05_balancing_comparison"
os.makedirs(results_dir, exist_ok=True)

original = pd.read_csv(
    "results/02_model_comparison/model_comparison.csv"
)

oversampling = pd.read_csv(
    "results/03_oversampling/oversampling_comparison.csv"
)

smote = pd.read_csv(
    "results/04_smote/smote_comparison.csv"
)

original["Method"] = "Original"
oversampling["Method"] = "Random Oversampling"
smote["Method"] = "SMOTENC"

combined = pd.concat(
    [original, oversampling, smote],
    ignore_index=True
)

combined.to_csv(
    os.path.join(results_dir, "balancing_comparison_all.csv"),
    index=False
)

metrics = [
    "Accuracy",
    "Precision_1",
    "Recall_1",
    "F1_1"
]

summary = combined.melt(
    id_vars=["Model", "Method"],
    value_vars=metrics,
    var_name="Metric",
    value_name="Score"
)

summary.to_csv(
    os.path.join(results_dir, "balancing_comparison_summary.csv"),
    index=False
)

for metric in metrics:

    plt.figure(figsize=(12, 6))

    sns.barplot(
        data=summary[summary["Metric"] == metric],
        x="Model",
        y="Score",
        hue="Method"
    )

    plt.title(f"{metric} Comparison - Balancing Methods")
    plt.xlabel("Machine Learning Models")
    plt.ylabel("Score")
    plt.ylim(0, 1)
    plt.xticks(rotation=20)
    plt.tight_layout()

    filename = metric.lower()

    plt.savefig(
        os.path.join(
            results_dir,
            f"balancing_{filename}_comparison.png"
        ),
        dpi=300
    )

    plt.close()

best_accuracy = combined.loc[
    combined["Accuracy"].idxmax()
]

best_recall = combined.loc[
    combined["Recall_1"].idxmax()
]

best_f1 = combined.loc[
    combined["F1_1"].idxmax()
]

print("\nCOMPLETE BALANCING COMPARISON")
print(
    combined[
        ["Model", "Method", "Accuracy", "Precision_1", "Recall_1", "F1_1"]
    ].to_string(index=False)
)

print("\nBEST RESULT BY ACCURACY:")
print(best_accuracy[["Model", "Method", "Accuracy"]].to_string())

print("\nBEST RESULT BY DISEASE RECALL:")
print(best_recall[["Model", "Method", "Recall_1"]].to_string())

print("\nBEST RESULT BY DISEASE F1-SCORE:")
print(best_f1[["Model", "Method", "F1_1"]].to_string())

print("\nAll balancing comparison results saved in results/05_balancing_comparison/")
