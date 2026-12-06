
import time
import joblib
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay
)

from featureextraction import FEATURE_NAMES

from trainmodel import (
    CueDetector,
    calculate_metrics,
    rule_based_predictions
)


ROOT = Path(__file__).resolve().parent.parent

MODEL_DIR = ROOT / "models/cue_detector"

RESULTS_DIR = ROOT / "docs/results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def load_models():

    scaler = joblib.load(
        MODEL_DIR / "scaler.joblib"
    )

    logistic = joblib.load(
        MODEL_DIR / "logistic.joblib"
    )

    checkpoint = torch.load(
        MODEL_DIR / "bestmodel.pt",
        map_location="cpu",
        weights_only=True
    )

    config = checkpoint["config"]

    model = CueDetector(
        input_size=len(FEATURE_NAMES),
        hidden_size=config["hidden_size"],
        dropout=config["dropout"]
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    return scaler, logistic, model


def predict_mlp(model, X):

    tensor = torch.tensor(
        X,
        dtype=torch.float32
    )

    with torch.no_grad():

        probabilities = torch.sigmoid(
            model(tensor)
        ).numpy()

    predictions = (
        probabilities >= 0.5
    ).astype(int)

    return predictions, probabilities


def benchmark(function, repetitions=200):

    # Warm up before measuring.

    for _ in range(10):

        function()

    times = []

    for _ in range(repetitions):

        start = time.perf_counter()

        function()

        elapsed = time.perf_counter() - start

        times.append(elapsed * 1000)

    return {
        "median_ms": float(np.median(times)),
        "mean_ms": float(np.mean(times)),
        "p95_ms": float(np.percentile(times, 95))
    }


def evaluate_dataset(
    df,
    dataset_name,
    scaler,
    logistic,
    model
):

    df = df.copy().reset_index(drop=True)

    X_raw = df[FEATURE_NAMES].to_numpy()

    X = scaler.transform(X_raw)

    y = df["label"].to_numpy()

    mlp_predictions, probabilities = predict_mlp(
        model, X
    )

    predictions = {

        "Rule-based": rule_based_predictions(df),

        "Logistic": logistic.predict(X),

        "MLP": mlp_predictions

    }

    results = []

    print("\n" + "=" * 60)

    print(f"DATASET: {dataset_name}")

    print(f"Examples: {len(df)}")

    for name, predicted in predictions.items():

        metrics = calculate_metrics(
            y, predicted
        )

        cm = confusion_matrix(
            y,
            predicted,
            labels=[0, 1]
        )

        tn, fp, fn, tp = cm.ravel()

        results.append({

            "dataset": dataset_name,

            "model": name,

            **metrics,

            "true_negatives": int(tn),

            "false_positives": int(fp),

            "false_negatives": int(fn),

            "true_positives": int(tp)

        })

        df[f"{name}_prediction"] = predicted

        df[f"{name}_correct"] = predicted == y

        fig, ax = plt.subplots(
            figsize=(6, 5)
        )

        display = ConfusionMatrixDisplay(
            confusion_matrix=cm,
            display_labels=[
                "Wait", "Respond"
            ]
        )

        display.plot(
            ax=ax,
            cmap="RdPu",
            colorbar=False
        )

        ax.set_title(
            f"{name}: {dataset_name}"
        )

        plt.tight_layout()

        plt.savefig(
            RESULTS_DIR /
            f"{dataset_name}_{name}_confusion.png",
            dpi=200
        )

        plt.close()

    df["MLP_probability"] = probabilities

    results_df = pd.DataFrame(results)

    print("\nMODEL COMPARISON:")

    print(
        results_df.round(4).to_string(
            index=False
        )
    )

    # Compare accuracy by performance category.

    category_results = df.groupby(
        "category"
    ).agg(

        examples=("label", "size"),

        rule_accuracy=(
            "Rule-based_correct", "mean"
        ),

        logistic_accuracy=(
            "Logistic_correct", "mean"
        ),

        mlp_accuracy=(
            "MLP_correct", "mean"
        )

    )

    print("\nACCURACY BY CATEGORY:")

    print(
        category_results.round(4).to_string()
    )

    category_results.to_csv(
        RESULTS_DIR /
        f"{dataset_name}_categories.csv"
    )

    category_results[[
        "rule_accuracy",
        "logistic_accuracy",
        "mlp_accuracy"
    ]].plot(

        kind="bar",

        figsize=(11, 6),

        color=[
            "#A8A8A8",
            "#659B92",
            "#D98FB4"
        ]

    )

    plt.ylabel("Accuracy")

    plt.xlabel("Performance category")

    plt.title(
        f"Accuracy by category: {dataset_name}"
    )

    plt.ylim(0, 1.05)

    plt.xticks(
        rotation=35,
        ha="right"
    )

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR /
        f"{dataset_name}_category_accuracy.png",
        dpi=200
    )

    plt.close()

    # Investigate incorrect MLP predictions.

    errors = df[
        df["MLP_prediction"] != df["label"]
    ].copy()

    print(f"\nMLP ERRORS: {len(errors)}")

    if not errors.empty:

        print(errors[[

            "expected_text",

            "spoken_text",

            "category",

            "label",

            "MLP_prediction",

            "MLP_probability"

        ]].to_string(index=False))

    errors.to_csv(
        RESULTS_DIR /
        f"{dataset_name}_mlp_errors.csv",
        index=False
    )

    df.to_csv(
        RESULTS_DIR /
        f"{dataset_name}_predictions.csv",
        index=False
    )

    return results_df


def main():

    scaler, logistic, model = load_models()

    synthetic = pd.read_csv(
        ROOT / "data/training/cuedataset.csv"
    )

    real = pd.read_csv(
        ROOT / "data/training/realcues_split.csv"
    )

    synthetic_test = synthetic[
        synthetic["split"] == "test"
    ]

    real_validation = real[
        real["split"] == "validation"
    ]

    results = []

    results.append(
        evaluate_dataset(
            synthetic_test,
            "synthetic_test",
            scaler,
            logistic,
            model
        )
    )

    results.append(
        evaluate_dataset(
            real_validation,
            "real_validation",
            scaler,
            logistic,
            model
        )
    )

    combined = pd.concat(
        results,
        ignore_index=True
    )

    combined.to_csv(
        RESULTS_DIR /
        "initial_evaluation.csv",
        index=False
    )

    # Benchmark single-example classifier latency.
    # All models receive already-extracted features.

    sample = real_validation.iloc[[0]]

    X_raw = sample[
        FEATURE_NAMES
    ].to_numpy()

    latency_results = []

    functions = {

        "Rule-based": lambda:
            rule_based_predictions(sample),

        "Logistic": lambda:
            logistic.predict(
                scaler.transform(X_raw)
            ),

        "MLP": lambda:
            predict_mlp(
                model,
                scaler.transform(X_raw)
            )

    }

    for name, function in functions.items():

        latency_results.append({

            "model": name,

            **benchmark(function)

        })

    latency_df = pd.DataFrame(
        latency_results
    )

    latency_df.to_csv(
        RESULTS_DIR /
        "classifier_latency.csv",
        index=False
    )

    print("\nCLASSIFIER LATENCY (milliseconds):")

    print(
        latency_df.round(4).to_string(
            index=False
        )
    )

    print("\nTRAINABLE PARAMETERS:")

    print(
        sum(
            p.numel()
            for p in model.parameters()
            if p.requires_grad
        )
    )

    print("\nEvaluation complete!")

    print(
        "Real test partition remains reserved."
    )


if __name__ == "__main__":

    main()
