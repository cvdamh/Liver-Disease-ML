
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from sklearn.metrics import make_scorer, precision_score, recall_score, f1_score

from imblearn.over_sampling import RandomOverSampler, SMOTENC
from imblearn.pipeline import Pipeline as ImbPipeline

results_dir = "results/06_cross_validation"
os.makedirs(results_dir, exist_ok=True)

df = pd.read_csv("data/processed_liver_data.csv")

X = df.drop(columns=["Liver_Disease"])
y = df["Liver_Disease"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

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

imputation = ColumnTransformer(
    transformers=[
        ("num", SimpleImputer(strategy="median"), numeric_features),
        ("cat", SimpleImputer(strategy="most_frequent"), categorical_features)
    ],
    remainder="drop"
)

preprocessing = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), list(range(9))),
        ("cat", OneHotEncoder(handle_unknown="ignore"), [9])
    ]
)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(
        random_state=42,
        max_depth=5
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=5,
        random_state=42
    ),
    "KNN": KNeighborsClassifier(
        n_neighbors=5,
        weights="uniform",
        metric="euclidean"
    ),
    "SVM": SVC(
        kernel="rbf",
        C=1.0,
        random_state=42
    )
}

sampling_methods = {
    "Original": None,
    "Random Oversampling": RandomOverSampler(random_state=42),
    "SMOTENC": SMOTENC(
        categorical_features=[9],
        random_state=42
    )
}

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

scoring = {
    "accuracy": "accuracy",
    "precision": make_scorer(precision_score, pos_label=1, zero_division=0),
    "recall": make_scorer(recall_score, pos_label=1, zero_division=0),
    "f1": make_scorer(f1_score, pos_label=1, zero_division=0)
}

results = []

for sampling_name, sampler in sampling_methods.items():

    for model_name, classifier in models.items():

        steps = [
            ("imputation", imputation)
        ]

        if sampler is not None:
            steps.append(("sampling", sampler))

        steps.extend([
            ("preprocessing", preprocessing),
            ("classifier", classifier)
        ])

        model = ImbPipeline(steps=steps)

        scores = cross_validate(
            model,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=-1
        )

        results.append({
            "Model": model_name,
            "Method": sampling_name,
            "Accuracy": scores["test_accuracy"].mean(),
            "Accuracy_STD": scores["test_accuracy"].std(),
            "Precision_1": scores["test_precision"].mean(),
            "Recall_1": scores["test_recall"].mean(),
            "F1_1": scores["test_f1"].mean()
        })

        print("\n" + "=" * 50)
        print(model_name, "-", sampling_name)
        print("=" * 50)
        print(f"Accuracy: {scores['test_accuracy'].mean():.4f}")
        print(f"Precision: {scores['test_precision'].mean():.4f}")
        print(f"Recall: {scores['test_recall'].mean():.4f}")
        print(f"F1-score: {scores['test_f1'].mean():.4f}")

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Accuracy",
    ascending=False
)

results_df.to_csv(
    os.path.join(results_dir, "cross_validation_results.csv"),
    index=False
)

for metric in ["Accuracy", "Precision_1", "Recall_1", "F1_1"]:

    plt.figure(figsize=(13, 7))

    sns.barplot(
        data=results_df,
        x="Model",
        y=metric,
        hue="Method"
    )

    plt.title(f"5-Fold Cross-Validation - {metric}")
    plt.xlabel("Machine Learning Models")
    plt.ylabel(metric)
    plt.ylim(0, 1)
    plt.xticks(rotation=20)
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            results_dir,
            f"cross_validation_{metric.lower()}.png"
        ),
        dpi=300
    )

    plt.close()

print("\nCROSS-VALIDATION SUMMARY")
print(results_df.to_string(index=False))

print("\nAll cross-validation results saved in results/06_cross_validation/")
