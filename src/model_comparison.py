
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support
)

results_dir = "results/02_model_comparison"
confusion_dir = os.path.join(results_dir, "confusion_matrices")

os.makedirs(confusion_dir, exist_ok=True)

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

numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]
)

categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ),
    "Decision Tree": DecisionTreeClassifier(
        random_state=42,
        class_weight="balanced",
        max_depth=5
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=5,
        random_state=42,
        class_weight="balanced"
    ),
    "KNN": KNeighborsClassifier(
        n_neighbors=5,
        weights="uniform",
        metric="euclidean"
    ),
    "SVM": SVC(
        kernel="rbf",
        C=1.0,
        class_weight="balanced",
        random_state=42
    )
}

results = []
confusion_matrices = {}

for name, classifier in models.items():

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier)
        ]
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    precision, recall, f1, support = precision_recall_fscore_support(
        y_test,
        y_pred,
        labels=[0, 1],
        zero_division=0
    )

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision_0": precision[0],
        "Recall_0": recall[0],
        "F1_0": f1[0],
        "Precision_1": precision[1],
        "Recall_1": recall[1],
        "F1_1": f1[1]
    })

    confusion_matrices[name] = confusion_matrix(
        y_test,
        y_pred,
        labels=[0, 1]
    )

    print("\n" + "=" * 50)
    print(name)
    print("=" * 50)
    print(f"Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print(classification_report(y_test, y_pred, zero_division=0))
    print("Confusion Matrix:")
    print(confusion_matrices[name])

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Accuracy",
    ascending=False
)

results_df.to_csv(
    os.path.join(results_dir, "model_comparison.csv"),
    index=False
)

plt.figure(figsize=(10, 6))

sns.barplot(
    data=results_df,
    x="Model",
    y="Accuracy"
)

plt.title("Model Accuracy Comparison")
plt.xlabel("Machine Learning Models")
plt.ylabel("Accuracy")
plt.ylim(0, 1)
plt.xticks(rotation=20)
plt.tight_layout()

plt.savefig(
    os.path.join(results_dir, "model_accuracy_comparison.png"),
    dpi=300
)

plt.close()

metrics_df = results_df.melt(
    id_vars="Model",
    value_vars=["Precision_1", "Recall_1", "F1_1"],
    var_name="Metric",
    value_name="Score"
)

plt.figure(figsize=(11, 6))

sns.barplot(
    data=metrics_df,
    x="Model",
    y="Score",
    hue="Metric"
)

plt.title("Model Performance Comparison - Disease Class")
plt.xlabel("Machine Learning Models")
plt.ylabel("Score")
plt.ylim(0, 1)
plt.xticks(rotation=20)
plt.tight_layout()

plt.savefig(
    os.path.join(results_dir, "model_metrics_comparison.png"),
    dpi=300
)

plt.close()

for name, matrix in confusion_matrices.items():

    plt.figure(figsize=(6, 5))

    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No Disease", "Liver Disease"],
        yticklabels=["No Disease", "Liver Disease"]
    )

    plt.title(f"{name} - Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")
    plt.tight_layout()

    filename = name.lower().replace(" ", "_")

    plt.savefig(
        os.path.join(confusion_dir, f"{filename}_confusion_matrix.png"),
        dpi=300
    )

    plt.close()

print("\nMODEL COMPARISON RESULTS")
print(results_df.to_string(index=False))

print("\nAll comparison results saved in results/02_model_comparison/")
print("Confusion matrices saved in results/02_model_comparison/confusion_matrices/")
