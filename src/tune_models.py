
import json
from pathlib import Path
from time import perf_counter

import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from sklearn.model_selection import (
    GridSearchCV,
    StratifiedGroupKFold
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from src.preprocessing import clean_text


ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

TARGETS = [
    "sentiment",
    "complaint_type",
    "priority"
]

FILENAMES = {
    "sentiment": "sentiment_pipeline.pkl",
    "complaint_type": "complaint_pipeline.pkl",
    "priority": "priority_baseline.pkl"
}


def build_pipeline():

    return Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                preprocessor=clean_text,
                max_features=5000,
                min_df=2,
                sublinear_tf=True
            )
        ),
        (
            "classifier",
            LogisticRegression(max_iter=1000)
        )
    ])


def get_param_grid():

    return [
        {
            "tfidf__ngram_range": [(1, 1), (1, 2)],

            "classifier": [
                LogisticRegression(
                    max_iter=1000,
                    random_state=42
                )
            ],

            "classifier__C": [0.1, 1, 10],

            "classifier__class_weight": [
                None, "balanced"
            ]
        },

        {
            "tfidf__ngram_range": [(1, 1), (1, 2)],

            "classifier": [
                MultinomialNB()
            ],

            "classifier__alpha": [0.1, 0.5, 1.0]
        },

        {
            "tfidf__ngram_range": [(1, 1), (1, 2)],

            "classifier": [
                LinearSVC(
                    random_state=42,
                    max_iter=5000
                )
            ],

            "classifier__C": [0.1, 1, 10],

            "classifier__class_weight": [
                None, "balanced"
            ]
        }
    ]


def evaluate(y_true, y_pred):

    return {
        "accuracy": accuracy_score(
            y_true, y_pred
        ),

        "precision": precision_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0
        ),

        "recall": recall_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0
        ),

        "f1": f1_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0
        )
    }


def save_confusion_matrix(
    y_true, y_pred, labels, target
):

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=labels
    )

    plt.figure(figsize=(10, 7))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels
    )

    plt.title(
        f"Optimized Model - {target.title()}"
    )

    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.xticks(rotation=45)
    plt.tight_layout()

    plt.savefig(
        FIGURES / f"{target}_tuned_cm.png",
        dpi=200
    )

    plt.close()


def tune_target(train_df, val_df, target):

    print("\n" + "=" * 65)
    print(f"TUNING: {target.upper()}")
    print("=" * 65)

    X_train = train_df["feedback_text"]
    y_train = train_df[target]

    X_val = val_df["feedback_text"]
    y_val = val_df[target]

    groups = train_df["clean_text"]

    cv = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    search = GridSearchCV(
        estimator=build_pipeline(),
        param_grid=get_param_grid(),
        scoring="f1_macro",
        cv=cv,
        n_jobs=2,
        verbose=1,
        refit=True,
        return_train_score=True,
        error_score="raise"
    )

    start = perf_counter()

    search.fit(
        X_train,
        y_train,
        groups=groups
    )

    elapsed = perf_counter() - start

    best_model = search.best_estimator_

    predictions = best_model.predict(X_val)

    metrics = evaluate(y_val, predictions)

    model_name = type(
        best_model.named_steps["classifier"]
    ).__name__

    print("\nBest model:", model_name)
    print("Best parameters:", search.best_params_)
    print("Best CV F1:", round(search.best_score_, 4))
    print("Validation metrics:", metrics)
    print("Training seconds:", round(elapsed, 2))

    print("\nClassification Report:\n")

    print(
        classification_report(
            y_val,
            predictions,
            zero_division=0
        )
    )

    joblib.dump(
        best_model,
        MODELS / FILENAMES[target]
    )

    pd.DataFrame(search.cv_results_).to_csv(
        REPORTS / f"{target}_gridsearch.csv",
        index=False
    )

    report = classification_report(
        y_val,
        predictions,
        output_dict=True,
        zero_division=0
    )

    with open(
        REPORTS / f"{target}_classification_report.json",
        "w"
    ) as f:

        json.dump(report, f, indent=4)

    save_confusion_matrix(
        y_val,
        predictions,
        sorted(y_train.unique()),
        target
    )

    return {
        "task": target,
        "model": model_name,
        "cv_f1": float(search.best_score_),
        **metrics,
        "training_seconds": elapsed,
        "best_params": str(search.best_params_)
    }


def main():

    sns.set_theme(style="whitegrid")

    MODELS.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(DATA / "train.csv")
    val_df = pd.read_csv(DATA / "validation.csv")

    assert not (
        set(train_df["clean_text"])
        & set(val_df["clean_text"])
    ), "Data leakage detected!"

    print("Training:", train_df.shape)
    print("Validation:", val_df.shape)
    print("No identical-text leakage detected")

    results = []

    for target in TARGETS:

        result = tune_target(
            train_df,
            val_df,
            target
        )

        results.append(result)

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        REPORTS / "tuned_model_results.csv",
        index=False
    )

    with open(
        REPORTS / "tuned_metrics.json",
        "w"
    ) as f:

        json.dump(results, f, indent=4)

    print("\n" + "=" * 65)
    print("FINAL TUNED MODEL RESULTS")
    print("=" * 65)

    print(
        results_df[
            [
                "task",
                "model",
                "cv_f1",
                "accuracy",
                "precision",
                "recall",
                "f1"
            ]
        ].round(4).to_string(index=False)
    )

    plt.figure(figsize=(10, 6))

    sns.barplot(
        data=results_df,
        x="task",
        y="f1",
        hue="task",
        legend=False
    )

    plt.title("Optimized Model Performance")
    plt.ylabel("Validation Macro F1")
    plt.ylim(0, 1.05)
    plt.tight_layout()

    plt.savefig(
        FIGURES / "tuned_model_comparison.png",
        dpi=200
    )

    plt.close()

    baseline_path = (
        REPORTS / "best_ml_models.csv"
    )

    if baseline_path.exists():

        baseline = pd.read_csv(baseline_path)

        comparison = baseline[
            ["task", "f1"]
        ].merge(
            results_df[["task", "f1"]],
            on="task",
            suffixes=("_baseline", "_tuned")
        )

        comparison["improvement"] = (
            comparison["f1_tuned"]
            - comparison["f1_baseline"]
        )

        comparison.to_csv(
            REPORTS / "baseline_vs_tuned.csv",
            index=False
        )

        print("\nBASELINE VS TUNED")

        print(
            comparison.round(4).to_string(
                index=False
            )
        )

    print("\nHyperparameter tuning completed!")
    print("Models saved in:", MODELS)
    print("Reports saved in:", REPORTS)


if __name__ == "__main__":
    main()
