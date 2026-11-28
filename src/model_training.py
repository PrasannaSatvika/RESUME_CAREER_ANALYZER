
from pathlib import Path
import json
import warnings

import joblib
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
)

warnings.filterwarnings("ignore")

# =========================================================
# PROJECT PATHS
# =========================================================

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = BASE_DIR / "data" / "career_dataset.csv"
MODEL_DIR = BASE_DIR / "models"
RESULT_DIR = BASE_DIR / "results"
REPORT_DIR = RESULT_DIR / "classification_reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# =========================================================
# DATASET CONFIGURATION
# =========================================================

FEATURE_COLUMNS = [
    "Subfields",
    "Programming Languages ",
    "Tools",
    "Skills",
    "Educational Background",
]

TARGET_COLUMN = "Field"


# =========================================================
# LOAD AND PREPARE DATA
# =========================================================

def load_dataset():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    required_columns = FEATURE_COLUMNS + [TARGET_COLUMN]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing dataset columns: {missing_columns}"
        )

    df = df[required_columns].copy()

    df = df.dropna(subset=[TARGET_COLUMN])

    for column in FEATURE_COLUMNS:
        df[column] = df[column].fillna("").astype(str)

    # Combine career-related information into one text feature.
    df["combined_features"] = df[FEATURE_COLUMNS].agg(
        " ".join, axis=1
    )

    df = df[df["combined_features"].str.strip() != ""]

    X = df["combined_features"]
    y = df[TARGET_COLUMN].astype(str).str.strip()

    # Remove any empty target labels.
    valid = y != ""
    X = X[valid]
    y = y[valid]

    return X, y


# =========================================================
# DEFINE MACHINE LEARNING MODELS
# =========================================================

def get_models():

    return {
        "Logistic Regression": LogisticRegression(
            max_iter=3000,
            C=2.0,
            class_weight="balanced",
            random_state=42,
        ),

        "Decision Tree": DecisionTreeClassifier(
            max_depth=35,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=42,
        ),

        "Support Vector Machine": LinearSVC(
            C=1.0,
            class_weight="balanced",
            max_iter=5000,
            random_state=42,
        ),
    }


# =========================================================
# CREATE MODEL PIPELINE
# =========================================================

def create_pipeline(classifier):

    return Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                lowercase=True,
                strip_accents="unicode",
                ngram_range=(1, 2),
                min_df=1,
                max_features=30000,
                sublinear_tf=True,
            ),
        ),
        ("classifier", classifier),
    ])


# =========================================================
# TRAIN AND EVALUATE MODELS
# =========================================================

def train_models():

    print("\n" + "=" * 55)
    print("CAREERMIND AI - MODEL TRAINING")
    print("=" * 55)

    X, y = load_dataset()

    print(f"\nTotal records: {len(X)}")
    print(f"Career domains: {y.nunique()}")

    class_counts = y.value_counts()

    print("\nCareer domain distribution:")
    print(class_counts.to_string())

    if class_counts.min() < 2:
        raise ValueError(
            "At least two records per career domain are required "
            "for stratified train-test splitting."
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    print(f"\nTraining records: {len(X_train)}")
    print(f"Testing records: {len(X_test)}")

    models = get_models()

    results = []
    trained_models = {}

    for model_name, classifier in models.items():

        print("\n" + "-" * 55)
        print(f"Training: {model_name}")
        print("-" * 55)

        pipeline = create_pipeline(classifier)

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)

        precision = precision_score(
            y_test,
            predictions,
            average="macro",
            zero_division=0,
        )

        recall = recall_score(
            y_test,
            predictions,
            average="macro",
            zero_division=0,
        )

        f1 = f1_score(
            y_test,
            predictions,
            average="macro",
            zero_division=0,
        )

        weighted_f1 = f1_score(
            y_test,
            predictions,
            average="weighted",
            zero_division=0,
        )

        results.append({
            "Model": model_name,
            "Accuracy": round(accuracy, 4),
            "Precision": round(precision, 4),
            "Recall": round(recall, 4),
            "F1-Score": round(f1, 4),
            "Weighted F1-Score": round(weighted_f1, 4),
        })

        trained_models[model_name] = pipeline

        safe_name = (
            model_name.lower()
            .replace(" ", "_")
        )

        model_path = MODEL_DIR / f"{safe_name}.joblib"

        joblib.dump(pipeline, model_path)

        report = classification_report(
            y_test,
            predictions,
            zero_division=0,
        )

        report_path = REPORT_DIR / f"{safe_name}_report.txt"

        report_path.write_text(
            report,
            encoding="utf-8",
        )

        print(f"Accuracy:  {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall:    {recall:.4f}")
        print(f"F1-Score:  {f1:.4f}")

        print(f"Model saved: {model_path}")

    # =====================================================
    # SAVE COMPARISON RESULTS
    # =====================================================

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by=["F1-Score", "Accuracy"],
        ascending=False,
    )

    comparison_path = RESULT_DIR / "model_comparison.csv"

    results_df.to_csv(
        comparison_path,
        index=False,
    )

    best_model_name = results_df.iloc[0]["Model"]

    best_model = trained_models[best_model_name]

    best_model_path = MODEL_DIR / "best_career_model.joblib"

    joblib.dump(best_model, best_model_path)

    summary = {
        "best_model": best_model_name,
        "target_column": TARGET_COLUMN,
        "career_domains": int(y.nunique()),
        "total_records": int(len(X)),
        "training_records": int(len(X_train)),
        "testing_records": int(len(X_test)),
        "evaluation_method": "80/20 stratified train-test split",
        "random_state": 42,
    }

    summary_path = RESULT_DIR / "training_summary.json"

    summary_path.write_text(
        json.dumps(summary, indent=4),
        encoding="utf-8",
    )

    print("\n" + "=" * 55)
    print("MODEL COMPARISON RESULTS")
    print("=" * 55)

    print(
        results_df.to_string(index=False)
    )

    print("\nBest Model:", best_model_name)

    print("\nSaved files:")
    print(comparison_path)
    print(best_model_path)
    print(summary_path)

    print("\nMODEL TRAINING COMPLETED SUCCESSFULLY!")


# =========================================================
# MAIN
# =========================================================

if __name__ == "__main__":
    train_models()
