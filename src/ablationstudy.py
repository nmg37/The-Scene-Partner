
import json
import joblib
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix

from featureextraction import FEATURE_NAMES

from acousticfeatures import ACOUSTIC_FEATURE_NAMES

from trainmodel import (
    train_network,
    calculate_metrics
)


ROOT = Path(__file__).resolve().parent.parent

MODEL_DIR = ROOT / "models/cue_detector/ablation"

RESULTS_DIR = ROOT / "docs/results"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


CONFIG = {

    "hidden_size": 16,

    "dropout": 0.1,

    "learning_rate": 0.001,

    "weight_decay": 0.0001

}


def run_experiment(
    name,
    train_df,
    val_df,
    feature_names
):

    print("\n" + "=" * 60)

    print(f"EXPERIMENT: {name}")

    print(f"Training examples: {len(train_df)}")

    print(f"Validation examples: {len(val_df)}")

    print(f"Input features: {len(feature_names)}")

    X_train = train_df[
        feature_names
    ].to_numpy()

    X_val = val_df[
        feature_names
    ].to_numpy()

    y_train = train_df["label"].to_numpy()

    y_val = val_df["label"].to_numpy()

    # Fit normalization on training data only.

    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)

    X_val = scaler.transform(X_val)

    model, history, metrics = train_network(

        X_train,

        y_train,

        X_val,

        y_val,

        CONFIG.copy()

    )

    model.eval()

    with torch.no_grad():

        inputs = torch.tensor(
            X_val,
            dtype=torch.float32
        )

        probabilities = torch.sigmoid(
            model(inputs)
        ).numpy()

        predictions = (
            probabilities >= 0.5
        ).astype(int)

    cm = confusion_matrix(
        y_val,
        predictions,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    # Save the trained experimental model.

    torch.save({

        "model_state_dict": model.state_dict(),

        "config": CONFIG.copy(),

        "feature_names": feature_names

    }, MODEL_DIR / f"{name}.pt")

    joblib.dump(
        scaler,
        MODEL_DIR / f"{name}_scaler.joblib"
    )

    # Save training history.

    with open(
        RESULTS_DIR / f"{name}_history.json",
        "w"
    ) as file:

        json.dump(
            history,
            file,
            indent=4
        )

    # Save individual predictions.

    predictions_df = val_df.copy()

    predictions_df["prediction"] = predictions

    predictions_df["probability"] = probabilities

    predictions_df["correct"] = (
        predictions == y_val
    )

    predictions_df.to_csv(

        RESULTS_DIR /
        f"{name}_predictions.csv",

        index=False

    )

    # Generate loss curves.

    plt.figure(figsize=(8, 5))

    plt.plot(

        history["train_loss"],

        label="Training loss",

        color="#D98FB4"

    )

    plt.plot(

        history["validation_loss"],

        label="Validation loss",

        color="#659B92"

    )

    plt.xlabel("Epoch")

    plt.ylabel("Binary cross-entropy loss")

    plt.title(name)

    plt.legend()

    plt.grid(alpha=0.2)

    plt.tight_layout()

    plt.savefig(

        RESULTS_DIR / f"{name}_loss.png",

        dpi=200

    )

    plt.close()

    return {

        "experiment": name,

        "training_examples": len(train_df),

        "input_features": len(feature_names),

        "parameters": sum(
            p.numel()
            for p in model.parameters()
        ),

        **metrics,

        "false_positives": int(fp),

        "false_negatives": int(fn)

    }


def main():

    synthetic = pd.read_csv(

        ROOT / "data/training/cuedataset.csv"

    )

    real = pd.read_csv(

        ROOT /
        "data/training/realcues_acoustic.csv"

    )

    synthetic_train = synthetic[
        synthetic["split"] == "train"
    ].copy()

    real_train = real[
        real["split"] == "train"
    ].copy()

    real_val = real[
        real["split"] == "validation"
    ].copy()

    assert len(synthetic_train) == 1426

    assert len(real_train) == 71

    assert len(real_val) == 22

    assert set(real["split"]) == {
        "train", "validation"
    }

    # Combine real and synthetic text training data.

    combined_train = pd.concat(

        [synthetic_train, real_train],

        ignore_index=True

    )

    text_features = list(FEATURE_NAMES)

    combined_features = (

        list(FEATURE_NAMES)

        + list(ACOUSTIC_FEATURE_NAMES)

    )

    experiments = [

        (
            "A1_synthetic_only",
            synthetic_train,
            text_features
        ),

        (
            "A2_synthetic_plus_real",
            combined_train,
            text_features
        ),

        (
            "B1_real_text_only",
            real_train,
            text_features
        ),

        (
            "B2_real_text_and_audio",
            real_train,
            combined_features
        )

    ]

    results = []

    for name, training_data, features in experiments:

        result = run_experiment(

            name,

            training_data,

            real_val,

            features

        )

        results.append(result)

    results_df = pd.DataFrame(results)

    results_df.to_csv(

        RESULTS_DIR /
        "ablation_results.csv",

        index=False

    )

    print("\n" + "=" * 60)

    print("ABLATION STUDY RESULTS")

    print(

        results_df.round(4).to_string(
            index=False
        )

    )

    # Generate comparison figure.

    names = [

        "Synthetic\nonly",

        "Synthetic\n+ real",

        "Real\ntext only",

        "Real\ntext + audio"

    ]

    x = np.arange(len(names))

    width = 0.35

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    ax.bar(

        x - width / 2,

        results_df["accuracy"],

        width,

        label="Accuracy",

        color="#D98FB4"

    )

    ax.bar(

        x + width / 2,

        results_df["f1"],

        width,

        label="F1 score",

        color="#659B92"

    )

    ax.set_xticks(x)

    ax.set_xticklabels(names)

    ax.set_ylim(0, 1.1)

    ax.set_ylabel("Score")

    ax.set_title(
        "Cue Detection Ablation Study"
    )

    ax.legend()

    ax.grid(
        axis="y",
        alpha=0.2
    )

    plt.tight_layout()

    plt.savefig(

        RESULTS_DIR /
        "ablation_comparison.png",

        dpi=200

    )

    plt.close()

    print("\nAblation study complete.")

    print(
        "All experiments evaluated on the "
        "same 22 real validation recordings."
    )

    print(
        "Real test recordings remain reserved."
    )


if __name__ == "__main__":

    main()
