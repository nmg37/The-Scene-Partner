
import random
import pandas as pd

from pathlib import Path

from featureextraction import (
    extract_features,
    FEATURE_NAMES
)


ROOT = Path(__file__).resolve().parent.parent

random.seed(2026)


FILLER_WORDS = [
    "um", "uh", "well", "like", "sorry"
]


def load_lines():

    path = ROOT / "data/traininglines.txt"

    with open(path, "r") as file:

        return [
            line.strip()
            for line in file
            if line.strip()
        ]


def generate_examples(line, other_lines):

    words = line.split()

    examples = []

    # 1. Complete dialogue

    examples.append(
        (line, 1, "complete")
    )

    # 2. Actor includes filler words

    for _ in range(5):

        modified = words.copy()

        position = random.randint(
            0, len(modified)
        )

        modified.insert(
            position,
            random.choice(FILLER_WORDS)
        )

        examples.append(
            (" ".join(modified), 1, "filler")
        )

    # 3. Actor skips beginning but reaches ending

    if len(words) >= 6:

        for start in range(1, len(words) - 3):

            spoken = " ".join(words[start:])

            examples.append(
                (spoken, 1, "skipped_beginning")
            )

    # 4. Actor accidentally skips a middle word

    if len(words) >= 5:

        for _ in range(5):

            modified = words.copy()

            position = random.randint(
                1, len(modified) - 3
            )

            modified.pop(position)

            examples.append(
                (" ".join(modified), 1, "missing_word")
            )

    # 5. Actor repeats a word

    for _ in range(3):

        modified = words.copy()

        position = random.randint(
            0, len(modified) - 1
        )

        modified.insert(
            position,
            modified[position]
        )

        examples.append(
            (" ".join(modified), 1, "repeated_word")
        )

    # 6. Actor pauses before finishing

    for end in range(1, len(words)):

        spoken = " ".join(words[:end])

        examples.append(
            (spoken, 0, "incomplete")
        )

    # 7. Actor begins speaking but restarts

    if len(words) >= 4:

        for _ in range(5):

            end = random.randint(
                1, len(words) - 1
            )

            spoken = " ".join(words[:end])

            spoken += " " + random.choice(FILLER_WORDS)

            examples.append(
                (spoken, 0, "hesitation")
            )

    # 8. Unrelated dialogue

    for _ in range(5):

        spoken = random.choice(other_lines)

        examples.append(
            (spoken, 0, "unrelated")
        )

    # 9. Actor says something that ends
    # with the same word, but is not their cue

    for _ in range(3):

        unrelated = random.choice(other_lines)

        modified = unrelated.split()

        modified[-1] = words[-1]

        examples.append(
            (" ".join(modified), 0, "false_cue")
        )

    # 10. Silence

    examples.append(
        ("", 0, "silence")
    )

    return examples


def generate_dataset():

    lines = load_lines()

    line_ids = list(range(len(lines)))

    split_rng = random.Random(2026)
    split_rng.shuffle(line_ids)

    train_ids = set(line_ids[:42])
    val_ids = set(line_ids[42:51])
    test_ids = set(line_ids[51:])

    records = []

    for line_id, line in enumerate(lines):

        if line_id in train_ids:
            split = "train"
            partition_ids = train_ids

        elif line_id in val_ids:
            split = "validation"
            partition_ids = val_ids

        else:
            split = "test"
            partition_ids = test_ids

        other_lines = [
            lines[i] for i in sorted(partition_ids)
            if i != line_id
        ]

        examples = generate_examples(
            line, other_lines
        )

        for spoken, label, category in examples:

            features = extract_features(
                line,
                spoken
            )

            record = {
                "line_id": line_id,
                "expected_text": line,
                "spoken_text": spoken,
                "label": label,
                "category": category,
                "source": "synthetic",
                "split": split
            }

            for name, value in zip(
                FEATURE_NAMES,
                features
            ):

                record[name] = float(value)

            records.append(record)

    df = pd.DataFrame(records)

    # Remove identical examples.

    df = df.drop_duplicates(
        subset=[
            "expected_text",
            "spoken_text",
            "label"
        ]
    )

    # Remove examples with contradictory labels.

    conflicts = df.groupby(
        ["expected_text", "spoken_text"]
    )["label"].transform("nunique")

    df = df[conflicts == 1].copy()

    df = df.sample(
        frac=1,
        random_state=2026
    ).reset_index(drop=True)

    output = ROOT / "data/training/cuedataset.csv"

    output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(output, index=False)

    print("\nDataset generated successfully!")

    print(f"Total examples: {len(df)}")

    print(f"Unique dialogue lines: {df.line_id.nunique()}")

    print("\nClass distribution:")

    print(df["label"].value_counts())

    print("\nCategory distribution:")

    print(df["category"].value_counts())

    print(f"\nSaved to: {output}")


if __name__ == "__main__":

    generate_dataset()
