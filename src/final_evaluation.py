
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve
)

results_dir = "results/08_final_evaluation"
os.makedirs(results_dir, exist_ok=True)

df = pd.read_csv("data/processed_liver_data.csv")

X = df.drop(columns=["Liver_Disease"])
y = df["Liver_Disease"]

numeric_features = [
    "Age",
    "TB",
    "DB",
    "Alkphos",
    "SGPT",
    "SGOT",
    "TP",
    "ALB",
    "AG_Ratio"
]

categorical_features = ["Gender"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=200,
        max_depth=5,
        random_state=42,
        class_weight="balanced"
    ))
])

model.fit(X_train, y_train)

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

metrics = {
    "Accuracy": accuracy_score(y_test, y_pred),
    "Precision": precision_score(y_test, y_pred, zero_division=0),
    "Recall": recall_score(y_test, y_pred, zero_division=0),
    "F1-Score": f1_score(y_test, y_pred, zero_division=0),
    "ROC-AUC": roc_auc_score(y_test, y_prob)
}

metrics_df = pd.DataFrame(
    list(metrics.items()),
    columns=["Metric", "Score"]
)

metrics_df.to_csv(
    os.path.join(results_dir, "final_metrics.csv"),
    index=False
)

report = classification_report(
    y_test,
    y_pred,
    target_names=["No Disease", "Liver Disease"],
    output_dict=True,
    zero_division=0
)

pd.DataFrame(report).transpose().to_csv(
    os.path.join(results_dir, "classification_report.csv")
)

matrix = confusion_matrix(y_test, y_pred, labels=[0, 1])

plt.figure(figsize=(7, 6))

sns.heatmap(
    matrix,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["No Disease", "Liver Disease"],
    yticklabels=["No Disease", "Liver Disease"]
)

plt.title("Final Random Forest - Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.tight_layout()

plt.savefig(
    os.path.join(results_dir, "final_confusion_matrix.png"),
    dpi=300
)

plt.close()

fpr, tpr, thresholds = roc_curve(y_test, y_prob)

plt.figure(figsize=(8, 6))

plt.plot(
    fpr,
    tpr,
    label=f"Random Forest (AUC = {metrics['ROC-AUC']:.3f})"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Classifier"
)

plt.title("Final Random Forest - ROC Curve")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.tight_layout()

plt.savefig(
    os.path.join(results_dir, "final_roc_curve.png"),
    dpi=300
)

plt.close()

predictions_df = pd.DataFrame({
    "Actual_Class": y_test.to_numpy(),
    "Predicted_Class": y_pred,
    "Disease_Probability": y_prob,
    "Prediction_Correct": y_test.to_numpy() == y_pred
})

predictions_df.to_csv(
    os.path.join(results_dir, "final_predictions.csv"),
    index=False
)

print("\nFINAL MODEL EVALUATION")
print("=" * 45)

for metric, score in metrics.items():
    print(f"{metric}: {score:.4f} ({score * 100:.2f}%)")

print("\nCLASSIFICATION REPORT")
print(classification_report(
    y_test,
    y_pred,
    target_names=["No Disease", "Liver Disease"],
    zero_division=0
))

print("\nCONFUSION MATRIX")
print(matrix)

print(f"\nAll final evaluation results saved in {results_dir}/")
