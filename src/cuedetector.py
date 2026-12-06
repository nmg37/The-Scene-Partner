
import torch
import joblib

from pathlib import Path

from featureextraction import (
    extract_features,
    FEATURE_NAMES
)

from trainmodel import CueDetector


ROOT = Path(__file__).resolve().parent.parent

MODEL_DIR = ROOT / "models/cue_detector/ablation"


MODES = {

    "balanced": "A2_synthetic_plus_real",

    "responsive": "B1_real_text_only",

    "classic": None

}


class LiveCueDetector:

    def __init__(
        self,
        mode="balanced",
        threshold=0.5
    ):

        if mode not in MODES:
            raise ValueError("Invalid cue detection mode.")

        if not 0 < threshold < 1:
            raise ValueError("Threshold must be between 0 and 1.")

        self.mode = mode

        self.threshold = threshold

        self.model = None

        self.scaler = None

        if mode == "classic":

            print("Using classic cue detection.")

            return

        model_name = MODES[mode]

        print(f"Loading cue detection model: {model_name}")

        checkpoint = torch.load(

            MODEL_DIR / f"{model_name}.pt",

            map_location="cpu",

            weights_only=True

        )

        config = checkpoint["config"]

        self.model = CueDetector(

            input_size=len(FEATURE_NAMES),

            hidden_size=config["hidden_size"],

            dropout=config["dropout"]

        )

        self.model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        self.model.eval()

        self.scaler = joblib.load(

            MODEL_DIR /
            f"{model_name}_scaler.joblib"

        )

        print("Cue detection model ready!")


    def predict(self, expected, spoken):

        features = extract_features(
            expected,
            spoken
        )

        # Never respond to an empty transcription.

        if not any(
            character.isalnum()
            for character in spoken
        ):

            return False, 0.0

        if self.mode == "classic":

            full_similarity = features[0]

            ending_similarity = features[1]

            respond = (

                ending_similarity >= 0.90

                or (

                    full_similarity >= 0.75

                    and ending_similarity >= 0.65

                )

            )

            return bool(respond), None

        scaled = self.scaler.transform(
            features.reshape(1, -1)
        )

        inputs = torch.tensor(
            scaled,
            dtype=torch.float32
        )

        with torch.no_grad():

            probability = torch.sigmoid(
                self.model(inputs)
            ).item()

        respond = probability >= self.threshold

        return respond, probability


if __name__ == "__main__":

    detector = LiveCueDetector(
        mode="balanced",
        threshold=0.5
    )

    expected = (
        "I wanted to save you this. "
        "I thought you'd understand."
    )

    examples = [

        expected,

        "I wanted to save you this.",

        "I thought you'd understand.",

        "I thought you would understand.",

        "I wanted to tell you earlier. "
        "I thought you would understand.",

        "What are we doing tomorrow?",

        ""

    ]

    print(f"\nEXPECTED: {expected}")

    for spoken in examples:

        respond, probability = detector.predict(
            expected,
            spoken
        )

        print(f"\nSpoken: {spoken}")

        print(
            f"Probability: {probability:.4f}"
        )

        print(
            "Decision:",
            "RESPOND" if respond else "WAIT"
        )
