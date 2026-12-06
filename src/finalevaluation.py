
import joblib
import torch
import numpy as np
import pandas as pd
import soundfile as sf
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay
)

from featureextraction import FEATURE_NAMES

from acousticfeatures import (
    ACOUSTIC_FEATURE_NAMES,
    extract_acoustic_features
)

from trainmodel import (
    CueDetector,
    calculate_metrics,
    rule_based_predictions
)

from evaluatemodel import (
    load_models,
    predict_mlp
)


ROOT = Path(__file__).resolve().parent.parent

MODEL_DIR = ROOT / "models/cue_detector"

RESULTS_DIR = ROOT / "docs/results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# Selected using validation results before
# evaluating the held-out test dataset.

SELECTED_MODEL = "A2_synthetic_plus_real"


def load_experimental_model(name):

    directory = MODEL_DIR / "ablation"

    checkpoint = torch.load(
        directory / f"{name}.pt",
        map_location="cpu",
        weights_only=True
    )

    config = checkpoint["config"]

    features = checkpoint["feature_names"]

    model = CueDetector(
        input_size=len(features),
        hidden_size=config["hidden_size"],
        dropout=config["dropout"]
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    scaler = joblib.load(
        directory / f"{name}_scaler.joblib"
    )

    return model, scaler, features


def main():

    real = pd.read_csv(
        ROOT /
        "data/training/realcues_split.csv"
    )

    test = real[
        real["split"] == "test"
    ].copy().reset_index(drop=True)

    assert len(test) == 22

    print("\nFINAL HELD-OUT EVALUATION")

    print(f"Test recordings: {len(test)}")

    print(
        f"Unique lines: "
        f"{test.line_id.nunique()}"
    )

    print(f"Selected deployment model: {SELECTED_MODEL}")

    # Verify that the test lines do not overlap
    # with training or validation lines.

    development_ids = set(
        real[real["split"] != "test"]["line_id"]
    )

    test_ids = set(test["line_id"])

    assert test_ids.isdisjoint(development_ids)

    # Extract acoustic features for test data.
    # No training or tuning takes place here.

    acoustic = []

    for _, row in test.iterrows():

        audio, sr = sf.read(
            ROOT / row["audio_file"],
            dtype="float32"
        )

        if audio.ndim > 1:

            audio = audio.mean(axis=1)

        acoustic.append(
            extract_acoustic_features(
                audio, sr
            )
        )

    acoustic_df = pd.DataFrame(
        acoustic,
        columns=ACOUSTIC_FEATURE_NAMES
    )

    test = pd.concat(
        [test, acoustic_df],
        axis=1
    )

    y = test["label"].to_numpy()

    # Load our original models.

    scaler, logistic, original = load_models()

    X = scaler.transform(
        test[FEATURE_NAMES].to_numpy()
    )

    original_predictions, original_probabilities = (
        predict_mlp(original, X)
    )

    predictions = {

        "Rule-based":
            rule_based_predictions(test),

        "Logistic":
            logistic.predict(X),

        "Original_MLP":
            original_predictions

    }

    test["Original_MLP_probability"] = (
        original_probabilities
    )

    # Load all four ablation models.

    experiments = [

        "A1_synthetic_only",

        "A2_synthetic_plus_real",

        "B1_real_text_only",

        "B2_real_text_and_audio"

    ]

    for name in experiments:

        model, model_scaler, features = (
            load_experimental_model(name)
        )

        inputs = model_scaler.transform(
            test[features].to_numpy()
        )

        predicted, probabilities = predict_mlp(
            model, inputs
        )

        predictions[name] = predicted

        test[f"{name}_probability"] = probabilities

    # Evaluate all seven models.

    results = []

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

            "model": name,

            **metrics,

            "true_negatives": int(tn),

            "false_positives": int(fp),

            "false_negatives": int(fn),

            "true_positives": int(tp),

            "correct": int(tn + tp)

        })

        test[f"{name}_prediction"] = predicted

        test[f"{name}_correct"] = (
            predicted == y
        )

        # Generate confusion matrix.

        fig, ax = plt.subplots(
            figsize=(6, 5)
        )

        display = ConfusionMatrixDisplay(

            confusion_matrix=cm,

            display_labels=[
                "Wait",
                "Respond"
            ]

        )

        display.plot(
            ax=ax,
            cmap="RdPu",
            colorbar=False
        )

        ax.set_title(
            f"Final test: {name}"
        )

        plt.tight_layout()

        plt.savefig(

            RESULTS_DIR /
            f"final_{name}_confusion.png",

            dpi=200

        )

        plt.close()

    # Save final performance metrics.

    results_df = pd.DataFrame(results)

    print("\nFINAL MODEL COMPARISON")

    print(
        results_df.round(4).to_string(
            index=False
        )
    )

    results_df.to_csv(

        RESULTS_DIR /
        "final_test_results.csv",

        index=False

    )

    test.to_csv(

        RESULTS_DIR /
        "final_test_predictions.csv",

        index=False

    )

    # Display selected deployment model results.

    selected_results = results_df[
        results_df["model"] == SELECTED_MODEL
    ]

    print("\nSELECTED DEPLOYMENT MODEL:")

    print(SELECTED_MODEL)

    print(
        selected_results.round(4).to_string(
            index=False
        )
    )

    # Detailed error analysis.

    errors = test[
        ~test[f"{SELECTED_MODEL}_correct"]
    ].copy()

    print(
        f"\nSELECTED MODEL ERRORS: {len(errors)}"
    )

    if errors.empty:

        print("No classification errors.")

    else:

        print(

            errors[[

                "expected_text",

                "spoken_text",

                "category",

                "label",

                f"{SELECTED_MODEL}_prediction",

                f"{SELECTED_MODEL}_probability"

            ]].to_string(index=False)

        )

    errors.to_csv(

        RESULTS_DIR /
        "final_selected_model_errors.csv",

        index=False

    )

    # Category-specific performance analysis.

    print("\nSELECTED MODEL CATEGORY ACCURACY:")

    categories = test.groupby(
        "category"
    ).agg(

        examples=("label", "size"),

        accuracy=(
            f"{SELECTED_MODEL}_correct", "mean"
        )

    )

    print(categories.to_string())

    categories.to_csv(

        RESULTS_DIR /
        "final_category_accuracy.csv"

    )

    # Plot accuracy by acting category.

    plt.figure(figsize=(10, 5))

    bars = plt.bar(

        categories.index,

        categories["accuracy"],

        color="#CB739E"

    )

    for bar, score in zip(
        bars,
        categories["accuracy"]
    ):

        plt.text(

            bar.get_x() + bar.get_width() / 2,

            score + 0.015,

            f"{score:.1%}",

            ha="center"

        )

    plt.ylabel("Accuracy")

    plt.xlabel("Performance category")

    plt.title(
        "Selected Model: Accuracy by Acting Category"
    )

    plt.ylim(0, 1.12)

    plt.xticks(
        rotation=30,
        ha="right"
    )

    plt.grid(
        axis="y",
        alpha=0.2
    )

    plt.tight_layout()

    plt.savefig(

        RESULTS_DIR /
        "final_selected_category_accuracy.png",

        dpi=200

    )

    plt.close()

    # Final comparison graph.

    plt.figure(figsize=(12, 6))

    colors = [

        "#CB739E" if name == SELECTED_MODEL
        else "#659B92" if name == "Logistic"
        else "#A8A8A8" if name == "Rule-based"
        else "#D9B5CA"

        for name in results_df["model"]

    ]

    bars = plt.bar(

        results_df["model"],

        results_df["accuracy"],

        color=colors

    )

    for bar, score in zip(
        bars,
        results_df["accuracy"]
    ):

        plt.text(

            bar.get_x() + bar.get_width()/2,

            score + 0.015,

            f"{score:.1%}",

            ha="center"

        )

    plt.ylabel("Accuracy")

    plt.title(
        "Final Held-Out Real Speech Evaluation"
    )

    plt.ylim(0, 1.12)

    plt.xticks(
        rotation=30,
        ha="right"
    )

    plt.tight_layout()

    plt.savefig(

        RESULTS_DIR /
        "final_model_comparison.png",

        dpi=200

    )

    plt.close()

    # Compare premature responses and missed cues.

    x = np.arange(len(results_df))

    width = 0.35

    fig, ax = plt.subplots(
        figsize=(12, 6)
    )

    ax.bar(

        x - width / 2,

        results_df["false_positives"],

        width,

        label="Premature responses",

        color="#D98FB4"

    )

    ax.bar(

        x + width / 2,

        results_df["false_negatives"],

        width,

        label="Missed cues",

        color="#659B92"

    )

    ax.set_xticks(x)

    ax.set_xticklabels(
        results_df["model"],
        rotation=30,
        ha="right"
    )

    ax.set_ylabel("Number of errors")

    ax.set_title(
        "Final Evaluation: Classification Error Types"
    )

    ax.legend()

    ax.grid(
        axis="y",
        alpha=0.2
    )

    plt.tight_layout()

    plt.savefig(

        RESULTS_DIR /
        "final_error_comparison.png",

        dpi=200

    )

    plt.close()

    print("\nFinal evaluation complete.")

    print(
        f"Selected deployment model: {SELECTED_MODEL}"
    )

    print(
        "Model selection was based on validation "
        "results and performer preference."
    )

    print(
        "No models were retrained or tuned "
        "using the test dataset."
    )


if __name__ == "__main__":

    main()
