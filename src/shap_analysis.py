
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier

results_dir = "results/07_shap"
os.makedirs(results_dir, exist_ok=True)

df = pd.read_csv("data/processed_liver_data.csv")

X = df.drop(columns=["Liver_Disease"])

if "Selector" in X.columns:
    X = X.drop(columns=["Selector"])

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

numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_transformer, numeric_features),
    ("categorical", categorical_transformer, categorical_features)
])

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

X_train_transformed = preprocessor.fit_transform(X_train)
X_test_transformed = preprocessor.transform(X_test)

feature_names = preprocessor.get_feature_names_out()

feature_names = [
    name.replace("numeric__", "").replace("categorical__", "")
    for name in feature_names
]

X_test_transformed_df = pd.DataFrame(
    X_test_transformed,
    columns=feature_names,
    index=X_test.index
)

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=5,
    random_state=42,
    class_weight="balanced"
)

model.fit(X_train_transformed, y_train)

explainer = shap.TreeExplainer(model)

shap_values = explainer.shap_values(X_test_transformed)

if isinstance(shap_values, list):
    shap_values = shap_values[1]
else:
    shap_values = np.asarray(shap_values)

    if shap_values.ndim == 3:
        shap_values = shap_values[:, :, 1]

expected_value = explainer.expected_value

if isinstance(expected_value, (list, np.ndarray)):
    base_value = np.asarray(expected_value).flatten()[1]
else:
    base_value = expected_value

plt.figure(figsize=(12, 8))

shap.summary_plot(
    shap_values,
    X_test_transformed_df,
    feature_names=feature_names,
    show=False
)

plt.title("SHAP Summary Plot - Random Forest")
plt.tight_layout()

plt.savefig(
    os.path.join(results_dir, "shap_summary.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.close()

plt.figure(figsize=(12, 8))

shap.summary_plot(
    shap_values,
    X_test_transformed_df,
    feature_names=feature_names,
    plot_type="bar",
    show=False
)

plt.title("SHAP Feature Importance - Random Forest")
plt.tight_layout()

plt.savefig(
    os.path.join(results_dir, "shap_feature_importance.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.close()

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Mean_Absolute_SHAP": np.abs(shap_values).mean(axis=0)
})

importance_df = importance_df.sort_values(
    by="Mean_Absolute_SHAP",
    ascending=False
)

importance_df.to_csv(
    os.path.join(results_dir, "shap_feature_importance.csv"),
    index=False
)

predictions = model.predict(X_test_transformed)

positive_indices = np.where(
    (predictions == 1) & (y_test.to_numpy() == 1)
)[0]

negative_indices = np.where(
    (predictions == 0) & (y_test.to_numpy() == 0)
)[0]

if len(positive_indices) == 0:
    positive_indices = np.where(predictions == 1)[0]

if len(negative_indices) == 0:
    negative_indices = np.where(predictions == 0)[0]

selected_samples = []

if len(positive_indices) > 0:
    selected_samples.append(
        ("Predicted_Disease", positive_indices[0])
    )

if len(negative_indices) > 0:
    selected_samples.append(
        ("Predicted_No_Disease", negative_indices[0])
    )

individual_results = []

for label, sample_index in selected_samples:

    actual_value = int(y_test.iloc[sample_index])
    predicted_value = int(predictions[sample_index])

    explanation = shap.Explanation(
        values=shap_values[sample_index],
        base_values=base_value,
        data=X_test_transformed_df.iloc[sample_index].values,
        feature_names=feature_names
    )

    shap.plots.waterfall(
        explanation,
        max_display=11,
        show=False
    )

    plt.title(f"Individual SHAP Explanation - {label}")
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            results_dir,
            f"shap_waterfall_{label.lower()}.png"
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    individual_results.append({
        "Sample_Index": X_test.index[sample_index],
        "Actual_Class": actual_value,
        "Predicted_Class": predicted_value,
        "Prediction_Correct": actual_value == predicted_value
    })

individual_df = pd.DataFrame(individual_results)

individual_df.to_csv(
    os.path.join(results_dir, "shap_individual_predictions.csv"),
    index=False
)

print("\nSHAP FEATURE IMPORTANCE")
print(importance_df.to_string(index=False))

print("\nINDIVIDUAL SHAP EXPLANATIONS")
print(individual_df.to_string(index=False))

print("\nSHAP ANALYSIS COMPLETED SUCCESSFULLY.")
print(f"All SHAP results saved in {results_dir}/")
