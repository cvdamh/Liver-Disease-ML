# Explainable Machine Learning for Liver Disease Classification Using Clinical Biomarkers

## Project Overview

This project investigates the application of machine learning algorithms for liver disease classification using clinical biomarker data.

Five machine learning algorithms are evaluated, and different class imbalance handling techniques are compared. SHAP (SHapley Additive exPlanations) is also used to improve model interpretability.

## Dataset

The project uses the Indian Liver Patient Dataset (ILPD) from the UCI Machine Learning Repository.

- Original records: 583
- Records after duplicate removal: 570
- Missing values: 4
- Target classes:
  - 1: Liver Disease
  - 0: No Liver Disease

## Machine Learning Algorithms

- Logistic Regression
- Decision Tree
- Random Forest
- K-Nearest Neighbors (KNN)
- Support Vector Machine (SVM)

## Class Imbalance Techniques

- Original imbalanced dataset
- Random Oversampling
- SMOTENC

## Evaluation Methods

- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC
- Confusion Matrix
- 5-Fold Stratified Cross-Validation

## Explainability

SHAP is used to analyze feature importance and explain individual model predictions.

## Final Model Evaluation

The final Random Forest model achieved the following results on the held-out test set:

| Metric | Score |
|---|---:|
| Accuracy | 71.93% |
| Precision | 87.69% |
| Recall | 70.37% |
| F1-Score | 78.08% |
| ROC-AUC | 79.54% |

## Project Structure

```text
Liver-Disease-ML/
├── data/
├── results/
├── src/
├── README.md
├── requirements.txt
└── .gitignore
```

## Installation

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Running the Project

Run the scripts from the project root directory:

```bash
python src/explore_data.py
python src/eda_analysis.py
python src/data_preparation.py
python src/model_comparison.py
python src/oversampling.py
python src/smote.py
python src/balancing_comparison.py
python src/cross_validation.py
python src/shap_analysis.py
python src/final_evaluation.py
```

## Disclaimer

This project is developed for academic and educational purposes. The results are not intended for clinical diagnosis or medical decision-making.