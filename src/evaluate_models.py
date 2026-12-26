
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.dummy import DummyClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from src.inference import get_analyzer, FEATURES


ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"


def evaluate(task, name, y_true, y_pred):

    metrics = {
        "task": task,
        "model": name,

        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),

        "precision": float(
            precision_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0
            )
        ),

        "recall": float(
            recall_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0
            )
        ),

        "f1": float(
            f1_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0
            )
        )
    }

    print("\n" + "=" * 60)
    print(task.upper(), "-", name)
    print("=" * 60)

    print(metrics)

    print(
        classification_report(
            y_true,
            y_pred,
            zero_division=0
        )
    )

    labels = sorted(
        set(y_true) | set(y_pred)
    )

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=labels
    )

    plt.figure(figsize=(9, 6))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels
    )

    plt.title(f"Test: {task} - {name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.xticks(rotation=45)
    plt.tight_layout()

    filename = (
        f"test_{task}_{name}"
        .lower()
        .replace(" ", "_")
    )

    plt.savefig(
        FIGURES / f"{filename}.png",
        dpi=200
    )

    plt.close()

    return metrics


def main():

    REPORTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(DATA / "train.csv")
    val = pd.read_csv(DATA / "validation.csv")
    test = pd.read_csv(DATA / "test.csv")

    train_groups = set(train["clean_text"])
    val_groups = set(val["clean_text"])
    test_groups = set(test["clean_text"])

    assert not train_groups & val_groups
    assert not train_groups & test_groups
    assert not val_groups & test_groups

    print("No identical-text leakage detected")
    print("Test records:", len(test))

    analyzer = get_analyzer()

    results = []

    models = {
        "sentiment": analyzer.sentiment_model,
        "complaint_type": analyzer.complaint_model,
        "priority": analyzer.priority_model
    }

    for task, model in models.items():

        predictions = model.predict(
            test["feedback_text"]
        )

        name = type(
            model.named_steps["classifier"]
        ).__name__

        results.append(
            evaluate(
                task,
                name,
                test[task],
                predictions
            )
        )

    dummy = DummyClassifier(
        strategy="most_frequent"
    )

    dummy.fit(
        np.zeros((len(train), 1)),
        train["priority"]
    )

    predictions = dummy.predict(
        np.zeros((len(test), 1))
    )

    results.append(
        evaluate(
            "priority",
            "Dummy Classifier",
            test["priority"],
            predictions
        )
    )

    combined_path = (
        MODELS / "priority_combined_baseline.pkl"
    )

    if combined_path.exists():

        combined = joblib.load(combined_path)

        predictions = combined.predict(
            test[FEATURES]
        )

        results.append(
            evaluate(
                "priority",
                "Combined Traditional ML",
                test["priority"],
                predictions
            )
        )

    for use_metadata in [False, True]:

        model, preprocessor, encoder = (
            analyzer.load_ann(use_metadata)
        )

        columns = (
            FEATURES
            if use_metadata
            else ["feedback_text"]
        )

        matrix = preprocessor.transform(
            test[columns]
        )

        if hasattr(matrix, "toarray"):
            matrix = matrix.toarray()

        matrix = np.asarray(
            matrix,
            dtype=np.float32
        )

        probabilities = model.predict(
            matrix,
            verbose=0
        )

        predictions = encoder.inverse_transform(
            np.argmax(probabilities, axis=1)
        )

        name = (
            "Combined ANN"
            if use_metadata
            else "Text-only ANN"
        )

        results.append(
            evaluate(
                "priority",
                name,
                test["priority"],
                predictions
            )
        )

    frame = pd.DataFrame(results)

    frame.to_csv(
        REPORTS / "final_test_results.csv",
        index=False
    )

    with open(
        REPORTS / "final_test_metrics.json",
        "w"
    ) as f:

        json.dump(results, f, indent=4)

    print("\n" + "=" * 65)
    print("FINAL HELD-OUT TEST RESULTS")
    print("=" * 65)

    print(
        frame.round(4).to_string(index=False)
    )

    priority = frame[
        frame["task"] == "priority"
    ]

    plt.figure(figsize=(10, 6))

    sns.barplot(
        data=priority,
        x="f1",
        y="model",
        hue="model",
        legend=False
    )

    plt.title("Priority Models - Held-out Test")
    plt.xlabel("Macro F1-score")
    plt.xlim(0, 1.05)
    plt.tight_layout()

    plt.savefig(
        FIGURES / "final_priority_comparison.png",
        dpi=200
    )

    plt.close()

    print("\nFinal test evaluation completed!")


if __name__ == "__main__":

    main()
