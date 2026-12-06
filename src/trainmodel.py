
import random
import copy
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import joblib

from pathlib import Path
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from featureextraction import FEATURE_NAMES


ROOT = Path(__file__).resolve().parent.parent

MODEL_DIR = ROOT / "models/cue_detector"
RESULTS_DIR = ROOT / "docs/results"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

SEED = 2026

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


# Define our neural network.

class CueDetector(nn.Module):

    def __init__(
        self,
        input_size=9,
        hidden_size=32,
        dropout=0.2
    ):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(input_size, hidden_size),

            nn.ReLU(),

            nn.Dropout(dropout),

            nn.Linear(hidden_size, hidden_size // 2),

            nn.ReLU(),

            nn.Dropout(dropout),

            nn.Linear(hidden_size // 2, 1)

        )

    def forward(self, x):

        return self.network(x).squeeze(-1)


# Calculate classification metrics.

def calculate_metrics(y_true, y_pred):

    return {
        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),

        "precision": float(
            precision_score(
                y_true, y_pred, zero_division=0
            )
        ),

        "recall": float(
            recall_score(
                y_true, y_pred, zero_division=0
            )
        ),

        "f1": float(
            f1_score(
                y_true, y_pred, zero_division=0
            )
        )
    }


# Reproduce our original rule-based classifier.

def rule_based_predictions(df):

    full = df["full_similarity"]

    ending = df["ending_similarity"]

    predictions = (
        (ending >= 0.90) |
        ((full >= 0.75) & (ending >= 0.65))
    )

    return predictions.astype(int).to_numpy()


# Train one neural network configuration.

def train_network(
    X_train,
    y_train,
    X_val,
    y_val,
    config
):

    torch.manual_seed(SEED)

    model = CueDetector(
        input_size=X_train.shape[1],
        hidden_size=config["hidden_size"],
        dropout=config["dropout"]
    )

    criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"]
    )

    train_x = torch.tensor(
        X_train, dtype=torch.float32
    )

    train_y = torch.tensor(
        y_train, dtype=torch.float32
    )

    val_x = torch.tensor(
        X_val, dtype=torch.float32
    )

    val_y = torch.tensor(
        y_val, dtype=torch.float32
    )

    dataset = TensorDataset(train_x, train_y)

    loader = DataLoader(
        dataset,
        batch_size=32,
        shuffle=True,
        generator=torch.Generator().manual_seed(SEED)
    )

    history = {
        "train_loss": [],
        "validation_loss": [],
        "validation_f1": []
    }

    best_loss = float("inf")
    best_weights = None
    best_epoch = 0

    patience = 15
    epochs_without_improvement = 0

    for epoch in range(150):

        model.train()

        total_loss = 0.0

        for X_batch, y_batch in loader:

            optimizer.zero_grad()

            logits = model(X_batch)

            loss = criterion(logits, y_batch)

            loss.backward()

            optimizer.step()

            total_loss += loss.item() * len(y_batch)

        train_loss = total_loss / len(dataset)

        model.eval()

        with torch.no_grad():

            val_logits = model(val_x)

            val_loss = criterion(
                val_logits, val_y
            ).item()

            probabilities = torch.sigmoid(
                val_logits
            )

            predictions = (
                probabilities >= 0.5
            ).int().numpy()

        val_f1 = f1_score(
            y_val,
            predictions,
            zero_division=0
        )

        history["train_loss"].append(train_loss)

        history["validation_loss"].append(val_loss)

        history["validation_f1"].append(val_f1)

        if val_loss < best_loss - 0.0001:

            best_loss = val_loss

            best_weights = copy.deepcopy(
                model.state_dict()
            )

            best_epoch = epoch + 1

            epochs_without_improvement = 0

        else:

            epochs_without_improvement += 1

        if (epoch + 1) % 10 == 0:

            print(
                f"Epoch {epoch + 1:3d} | "
                f"Train loss: {train_loss:.4f} | "
                f"Val loss: {val_loss:.4f} | "
                f"Val F1: {val_f1:.4f}"
            )

        if epochs_without_improvement >= patience:

            print(
                f"Early stopping at epoch {epoch + 1}"
            )

            break

    model.load_state_dict(best_weights)

    model.eval()

    with torch.no_grad():

        predictions = (
            torch.sigmoid(model(val_x)) >= 0.5
        ).int().numpy()

    metrics = calculate_metrics(
        y_val,
        predictions
    )

    metrics["best_epoch"] = best_epoch

    return model, history, metrics


# Main training pipeline.

def main():

    df = pd.read_csv(
        ROOT / "data/training/cuedataset.csv"
    )

    train_df = df[df["split"] == "train"]

    val_df = df[df["split"] == "validation"]

    test_df = df[df["split"] == "test"]

    # Verify that expected dialogue does not
    # overlap between partitions.

    train_ids = set(train_df["line_id"])

    val_ids = set(val_df["line_id"])

    test_ids = set(test_df["line_id"])

    assert train_ids.isdisjoint(val_ids)

    assert train_ids.isdisjoint(test_ids)

    assert val_ids.isdisjoint(test_ids)

    print("\nDATASET SPLIT")

    print(
        f"Training: {len(train_df)} examples, "
        f"{len(train_ids)} lines"
    )

    print(
        f"Validation: {len(val_df)} examples, "
        f"{len(val_ids)} lines"
    )

    print(
        f"Test: {len(test_df)} examples, "
        f"{len(test_ids)} lines"
    )

    X_train = train_df[FEATURE_NAMES].to_numpy()

    X_val = val_df[FEATURE_NAMES].to_numpy()

    y_train = train_df["label"].to_numpy()

    y_val = val_df["label"].to_numpy()

    # Fit normalization ONLY on training data.

    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)

    X_val = scaler.transform(X_val)

    joblib.dump(
        scaler,
        MODEL_DIR / "scaler.joblib"
    )

    results = []

    # Baseline 1: Existing manually designed rules.

    rule_predictions = rule_based_predictions(
        val_df
    )

    rule_metrics = calculate_metrics(
        y_val,
        rule_predictions
    )

    results.append({
        "model": "Rule-based baseline",
        **rule_metrics
    })

    # Baseline 2: Logistic regression.

    logistic = LogisticRegression(
        max_iter=1000,
        random_state=SEED
    )

    logistic.fit(X_train, y_train)

    logistic_predictions = logistic.predict(X_val)

    logistic_metrics = calculate_metrics(
        y_val,
        logistic_predictions
    )

    results.append({
        "model": "Logistic regression",
        **logistic_metrics
    })

    joblib.dump(
        logistic,
        MODEL_DIR / "logistic.joblib"
    )

    # Three neural network configurations.

    configs = [

        {
            "name": "MLP_small",
            "hidden_size": 16,
            "dropout": 0.1,
            "learning_rate": 0.001,
            "weight_decay": 0.0001
        },

        {
            "name": "MLP_medium",
            "hidden_size": 32,
            "dropout": 0.2,
            "learning_rate": 0.001,
            "weight_decay": 0.0001
        },

        {
            "name": "MLP_large",
            "hidden_size": 64,
            "dropout": 0.3,
            "learning_rate": 0.001,
            "weight_decay": 0.0001
        }

    ]

    best_model = None
    best_config = None
    best_f1 = -1.0

    histories = {}

    for config in configs:

        print(f"\nTRAINING {config['name']}")

        model, history, metrics = train_network(
            X_train,
            y_train,
            X_val,
            y_val,
            config
        )

        histories[config["name"]] = history

        results.append({
            "model": config["name"],
            **metrics
        })

        if metrics["f1"] > best_f1:

            best_f1 = metrics["f1"]

            best_model = model

            best_config = config.copy()

    # Save the selected neural network.

    torch.save(
        {
            "model_state_dict": best_model.state_dict(),
            "config": best_config,
            "feature_names": FEATURE_NAMES
        },
        MODEL_DIR / "bestmodel.pt"
    )

    with open(
        RESULTS_DIR / "training_history.json", "w"
    ) as file:

        json.dump(histories, file, indent=4)

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        RESULTS_DIR / "validation_results.csv",
        index=False
    )

    print("\nVALIDATION RESULTS")

    print(
        results_df.round(4).to_string(index=False)
    )

    print(
        f"\nBest neural network: "
        f"{best_config['name']}"
    )

    print(f"Validation F1: {best_f1:.4f}")

    # Generate training curve figures.

    for name, history in histories.items():

        plt.figure(figsize=(9, 5))

        plt.plot(
            history["train_loss"],
            label="Training loss",
            color="#D98FB4",
            linewidth=2
        )

        plt.plot(
            history["validation_loss"],
            label="Validation loss",
            color="#659B92",
            linewidth=2
        )

        plt.xlabel("Epoch")

        plt.ylabel("Binary cross-entropy loss")

        plt.title(f"Training curves: {name}")

        plt.legend()

        plt.grid(alpha=0.2)

        plt.tight_layout()

        plt.savefig(
            RESULTS_DIR / f"{name}_loss.png",
            dpi=200
        )

        plt.close()

    print("\nModels and results saved successfully!")

    print(
        "The test set has not been used "
        "to evaluate or select a model."
    )


if __name__ == "__main__":

    main()
