
import re
import numpy as np

from difflib import SequenceMatcher
from collections import Counter


FEATURE_NAMES = [
    "full_similarity",
    "ending_similarity",
    "word_coverage",
    "length_ratio",
    "final_word_match",
    "ending_phrase_present",
    "ending_word_coverage",
    "ordered_word_similarity",
    "prefix_similarity"
]


def normalize_text(text):

    text = text.lower()
    text = re.sub(r"[^\w\s]", "", text)

    return " ".join(text.split())


def similarity(text1, text2):

    return SequenceMatcher(
        None, text1, text2
    ).ratio()


def word_coverage(expected_words, spoken_words):

    if not expected_words:
        return 0.0

    expected_counts = Counter(expected_words)
    spoken_counts = Counter(spoken_words)

    common_words = expected_counts & spoken_counts

    return sum(common_words.values()) / len(expected_words)


def extract_features(expected_text, spoken_text):

    expected = normalize_text(expected_text)
    spoken = normalize_text(spoken_text)

    expected_words = expected.split()
    spoken_words = spoken.split()

    if not expected_words or not spoken_words:

        return np.zeros(
            len(FEATURE_NAMES),
            dtype=np.float32
        )

    # Feature 1: Similarity of entire dialogue

    full_similarity = similarity(expected, spoken)

    # Feature 2: Similarity of ending cue

    cue_length = min(5, len(expected_words))

    expected_ending = expected_words[-cue_length:]
    spoken_ending = spoken_words[-cue_length:]

    ending_similarity = similarity(
        " ".join(expected_ending),
        " ".join(spoken_ending)
    )

    # Feature 3: Fraction of expected words spoken

    coverage = word_coverage(
        expected_words,
        spoken_words
    )

    # Feature 4: Relative dialogue length

    length_ratio = min(
        len(spoken_words) / len(expected_words),
        2.0
    )

    # Feature 5: Final word matches

    final_word_match = float(
        expected_words[-1] == spoken_words[-1]
    )

    # Feature 6: Complete ending phrase matches

    ending_phrase_present = float(
        expected_ending == spoken_ending
    )

    # Feature 7: Ending word coverage

    ending_coverage = word_coverage(
        expected_ending,
        spoken_ending
    )

    # Feature 8: Word-level sequence similarity

    ordered_similarity = SequenceMatcher(
        None,
        expected_words,
        spoken_words
    ).ratio()

    # Feature 9: Similarity to beginning of line

    expected_prefix = expected_words[:len(spoken_words)]

    prefix_similarity = similarity(
        " ".join(expected_prefix),
        spoken
    )

    features = np.array([
        full_similarity,
        ending_similarity,
        coverage,
        length_ratio,
        final_word_match,
        ending_phrase_present,
        ending_coverage,
        ordered_similarity,
        prefix_similarity
    ], dtype=np.float32)

    return features


if __name__ == "__main__":

    expected = (
        "I wanted to save you this. "
        "I thought you'd understand."
    )

    examples = {
        "Complete line": expected,

        "Incomplete line":
            "I wanted to save you this.",

        "Skipped beginning":
            "I thought you'd understand.",

        "Paraphrased ending":
            "I wanted to save you this. "
            "I thought you would understand.",

        "Unrelated speech":
            "What are we doing tomorrow?",

        "Silence":
            ""
    }

    for name, spoken in examples.items():

        print(f"\n--- {name} ---")

        print(f"Spoken: {spoken}")

        features = extract_features(
            expected,
            spoken
        )

        for feature_name, value in zip(
            FEATURE_NAMES,
            features
        ):

            print(f"{feature_name}: {value:.3f}")
