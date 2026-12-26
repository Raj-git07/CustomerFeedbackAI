
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns

from tensorflow import keras
from tensorflow.keras import layers, callbacks

from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import (
    LabelEncoder,
    OneHotEncoder,
    StandardScaler
)
from sklearn.dummy import DummyClassifier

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

SEED = 42
EPOCHS = 50
BATCH_SIZE = 128

TEXT_COL = "feedback_text"

CAT_COLS = [
    "channel",
    "customer_type"
]

NUM_COLS = [
    "order_value",
    "days_as_customer"
]

FEATURES = [TEXT_COL] + CAT_COLS + NUM_COLS

TARGET = "priority"

keras.utils.set_random_seed(SEED)


def make_preprocessor(use_metadata=False):

    transformers = [
        (
            "text",
            TfidfVectorizer(
                preprocessor=clean_text,
                max_features=2000,
                ngram_range=(1, 2),
                min_df=2,
                sublinear_tf=True,
                dtype=np.float32
            ),
            TEXT_COL
        )
    ]

    if use_metadata:

        transformers.extend([
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore"
                ),
                CAT_COLS
            ),
            (
                "numerical",
                StandardScaler(),
                NUM_COLS
            )
        ])

    return ColumnTransformer(transformers)


def to_dense(matrix):

    if hasattr(matrix, "toarray"):
        matrix = matrix.toarray()

    return np.asarray(
        matrix,
        dtype=np.float32
    )


def build_model(input_dim, num_classes):

    model = keras.Sequential([
        layers.Input(shape=(input_dim,)),

        layers.Dense(
            128,
            activation="relu",
            kernel_regularizer=keras.regularizers.l2(
                0.0001
            )
        ),

        layers.Dropout(0.3),

        layers.Dense(
            64,
            activation="relu"
        ),

        layers.Dropout(0.2),

        layers.Dense(
            num_classes,
            activation="softmax"
        )
    ])

    model.compile(
        optimizer=keras.optimizers.Adam(
            learning_rate=0.001
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


def evaluate(y_true, y_pred):

    return {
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


def plot_history(history, name):

    hist = pd.DataFrame(history.history)

    hist.to_csv(
        REPORTS / f"{name}_history.csv",
        index=False
    )

    fig, axes = plt.subplots(
        1, 2,
        figsize=(14, 5)
    )

    axes[0].plot(
        hist["accuracy"],
        label="Training"
    )

    axes[0].plot(
        hist["val_accuracy"],
        label="Validation"
    )

    axes[0].set_title("Model Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()

    axes[1].plot(
        hist["loss"],
        label="Training"
    )

    axes[1].plot(
        hist["val_loss"],
        label="Validation"
    )

    axes[1].set_title("Model Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()

    plt.tight_layout()

    plt.savefig(
        FIGURES / f"{name}_training.png",
        dpi=200
    )

    plt.close()


def plot_confusion(
    y_true,
    y_pred,
    labels,
    name
):

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=labels
    )

    plt.figure(figsize=(7, 6))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels
    )

    plt.title(f"{name} - Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()

    plt.savefig(
        FIGURES / f"{name}_cm.png",
        dpi=200
    )

    plt.close()


def train_experiment(
    train_df,
    val_df,
    encoder,
    use_metadata,
    name
):

    print("\n" + "=" * 65)
    print("TRAINING:", name.upper())
    print("=" * 65)

    keras.backend.clear_session()
    keras.utils.set_random_seed(SEED)

    preprocessor = make_preprocessor(
        use_metadata
    )

    X_train = to_dense(
        preprocessor.fit_transform(
            train_df[FEATURES]
        )
    )

    X_val = to_dense(
        preprocessor.transform(
            val_df[FEATURES]
        )
    )

    y_train = encoder.transform(
        train_df[TARGET]
    )

    y_val = encoder.transform(
        val_df[TARGET]
    )

    print("Training shape:", X_train.shape)
    print("Validation shape:", X_val.shape)

    model = build_model(
        X_train.shape[1],
        len(encoder.classes_)
    )

    model.summary()

    early_stop = callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True
    )

    reduce_lr = callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        min_lr=0.00001
    )

    start = perf_counter()

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=[
            early_stop,
            reduce_lr
        ],
        verbose=1
    )

    elapsed = perf_counter() - start

    probabilities = model.predict(
        X_val,
        verbose=0
    )

    predictions = encoder.inverse_transform(
        np.argmax(probabilities, axis=1)
    )

    metrics = evaluate(
        val_df[TARGET],
        predictions
    )

    print("\nValidation metrics:", metrics)

    print(
        classification_report(
            val_df[TARGET],
            predictions,
            zero_division=0
        )
    )

    plot_history(history, name)

    plot_confusion(
        val_df[TARGET],
        predictions,
        encoder.classes_,
        name
    )

    model.save(
        MODELS / f"{name}.keras"
    )

    joblib.dump(
        preprocessor,
        MODELS / f"{name}_preprocessor.pkl"
    )

    return {
        "model": name,
        "use_metadata": use_metadata,
        **metrics,
        "epochs_trained": len(history.history["loss"]),
        "training_seconds": elapsed
    }


def compare_baselines(val_df, train_df):

    results = []

    dummy = DummyClassifier(
        strategy="most_frequent"
    )

    dummy.fit(
        np.zeros((len(train_df), 1)),
        train_df[TARGET]
    )

    dummy_predictions = dummy.predict(
        np.zeros((len(val_df), 1))
    )

    results.append({
        "model": "Dummy Classifier",
        **evaluate(
            val_df[TARGET],
            dummy_predictions
        )
    })

    baseline_path = (
        MODELS / "priority_baseline.pkl"
    )

    if baseline_path.exists():

        baseline = joblib.load(
            baseline_path
        )

        predictions = baseline.predict(
            val_df[TEXT_COL]
        )

        results.append({
            "model": "Tuned Traditional ML",
            **evaluate(
                val_df[TARGET],
                predictions
            )
        })

    combined_path = (
        MODELS / "priority_combined_baseline.pkl"
    )

    if combined_path.exists():

        baseline = joblib.load(
            combined_path
        )

        predictions = baseline.predict(
            val_df[FEATURES]
        )

        results.append({
            "model": "Combined Traditional ML",
            **evaluate(
                val_df[TARGET],
                predictions
            )
        })

    return results


def main():

    sns.set_theme(style="whitegrid")

    MODELS.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(DATA / "train.csv")
    val_df = pd.read_csv(DATA / "validation.csv")
    test_df = pd.read_csv(DATA / "test.csv")

    train_groups = set(train_df["clean_text"])
    val_groups = set(val_df["clean_text"])
    test_groups = set(test_df["clean_text"])

    assert not train_groups & val_groups
    assert not train_groups & test_groups
    assert not val_groups & test_groups

    print("No identical-text leakage detected")

    print("Training:", train_df.shape)
    print("Validation:", val_df.shape)
    print("Testing:", test_df.shape)

    encoder = LabelEncoder()

    encoder.fit(train_df[TARGET])

    print("Priority classes:", encoder.classes_)

    joblib.dump(
        encoder,
        MODELS / "priority_label_encoder.pkl"
    )

    ann_results = []

    ann_results.append(
        train_experiment(
            train_df,
            val_df,
            encoder,
            use_metadata=False,
            name="priority_text_ann"
        )
    )

    ann_results.append(
        train_experiment(
            train_df,
            val_df,
            encoder,
            use_metadata=True,
            name="priority_combined_ann"
        )
    )

    best = max(
        ann_results,
        key=lambda item: item["f1"]
    )

    best_name = best["model"]

    best_model = keras.models.load_model(
        MODELS / f"{best_name}.keras"
    )

    best_preprocessor = joblib.load(
        MODELS / f"{best_name}_preprocessor.pkl"
    )

    best_model.save(
        MODELS / "priority_ann.keras"
    )

    joblib.dump(
        best_preprocessor,
        MODELS / "priority_ann_preprocessor.pkl"
    )

    with open(
        MODELS / "priority_ann_config.json",
        "w"
    ) as f:

        json.dump({
            "selected_model": best_name,
            "use_metadata": best["use_metadata"],
            "classes": encoder.classes_.tolist(),
            "input_features": (
                FEATURES
                if best["use_metadata"]
                else [TEXT_COL]
            )
        }, f, indent=4)

    results = compare_baselines(
        val_df,
        train_df
    )

    results.extend(ann_results)

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        "f1",
        ascending=False
    )

    results_df.to_csv(
        REPORTS / "ann_comparison.csv",
        index=False
    )

    with open(
        REPORTS / "ann_metrics.json",
        "w"
    ) as f:

        json.dump(
            ann_results,
            f,
            indent=4
        )

    print("\n" + "=" * 65)
    print("FINAL VALIDATION COMPARISON")
    print("=" * 65)

    print(
        results_df[
            [
                "model",
                "accuracy",
                "precision",
                "recall",
                "f1"
            ]
        ].round(4).to_string(index=False)
    )

    plt.figure(figsize=(11, 6))

    sns.barplot(
        data=results_df,
        x="f1",
        y="model",
        hue="model",
        legend=False
    )

    plt.title("Traditional ML vs ANN")
    plt.xlabel("Validation Macro F1")
    plt.xlim(0, 1.05)
    plt.tight_layout()

    plt.savefig(
        FIGURES / "ml_vs_ann.png",
        dpi=200
    )

    plt.close()

    print("\nBest ANN:", best_name)
    print("Best ANN validation F1:", best["f1"])
    print("Uses metadata:", best["use_metadata"])

    print("\nANN training completed successfully!")
    print("Models saved in:", MODELS)
    print("Reports saved in:", REPORTS)


if __name__ == "__main__":
    main()
