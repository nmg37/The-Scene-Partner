
import csv
import time
import random
import soundfile as sf
import sounddevice as sd
import numpy as np

from pathlib import Path

from speechrecognition import SpeechRecognizer

from featureextraction import (
    extract_features,
    FEATURE_NAMES
)


ROOT = Path(__file__).resolve().parent.parent

RECORDING_DIR = ROOT / "data/recordings"

OUTPUT = ROOT / "data/training/realcues.csv"

RECORDING_DIR.mkdir(
    parents=True,
    exist_ok=True
)


CONDITIONS = [

    (
        "complete",
        1,
        "Read the full line naturally."
    ),

    (
        "incomplete",
        0,
        "Say only the beginning, then take a dramatic pause."
    ),

    (
        "skipped_beginning",
        1,
        "Skip some of the beginning but deliver the ending."
    ),

    (
        "hesitation",
        0,
        "Start speaking, hesitate, and stop before the ending."
    ),

    (
        "quiet_complete",
        1,
        "Deliver the full line very quietly."
    ),

    (
        "paraphrased_complete",
        1,
        "Change a few words but complete the thought."
    )

]

def record_manually(duration=6):

    print("\nGet ready...")

    time.sleep(0.5)

    print("recording-act now!", flush=True)

    audio = sd.rec(
        int(duration * 16000),
        samplerate=16000,
        channels=1,
        dtype="float32"
    )

    sd.wait()

    print("Recording complete!")

    return audio.flatten()

def main():

    with open(
        ROOT / "data/recordinglines.txt",
        "r"
    ) as file:

        lines = [
            line.strip()
            for line in file
            if line.strip()
        ]

    tasks = []

    for line_id, line in enumerate(lines):

        for category, label, instruction in CONDITIONS:

            if (
                len(line.split()) < 5
                and category == "skipped_beginning"
            ):
                continue

            tasks.append(
                (
                    line_id,
                    line,
                    category,
                    label,
                    instruction
                )
            )

    random.Random(2026).shuffle(tasks)

    fieldnames = [

        "recording_id",
        "line_id",
        "expected_text",
        "spoken_text",
        "label",
        "category",
        "source",
        "audio_file",
        "duration",
        "transcription_latency",

        *FEATURE_NAMES

    ]

    completed_ids = set()

    if OUTPUT.exists():

        with open(OUTPUT, "r") as file:

            for row in csv.DictReader(file):

                completed_ids.add(
                    row["recording_id"]
                )

    recognizer = SpeechRecognizer()

    needs_header = (
        not OUTPUT.exists()
        or OUTPUT.stat().st_size == 0
    )

    with open(
        OUTPUT,
        "a",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        if needs_header:

            writer.writeheader()

        for index, task in enumerate(tasks):

            (
                line_id,
                expected,
                category,
                intended_label,
                instruction
            ) = task

            recording_id = (
                f"line{line_id:03d}_{category}"
            )

            if recording_id in completed_ids:

                continue

            while True:

                print("\n" + "=" * 55)

                print(
                    f"Recording {index + 1}/{len(tasks)}"
                )

                print(f"\nLINE: {expected}")

                print(f"\nDIRECTION: {instruction}")

                response = input(
                    "\nEnter to record, "
                    "s to skip, q to quit: "
                ).strip().lower()

                if response == "q":

                    print("Progress saved.")

                    return

                if response == "s":

                    break

                audio = record_manually()

                if audio is None or len(audio) == 0:

                    print("No audio detected. Try again.")

                    continue

                start = time.perf_counter()

                spoken = recognizer.transcribe(audio)

                latency = time.perf_counter() - start

                print(f"\nTranscription: {spoken}")

                label_input = input(
                    "Did you actually complete "
                    "your intended turn? "
                    "[1=yes, 0=no, "
                    "Enter=use intended label, r=retry]: "
                ).strip().lower()

                if label_input == "r":

                    continue

                if label_input in ["0", "1"]:

                    label = int(label_input)

                elif label_input == "":

                    label = intended_label

                else:

                    print("Invalid label. Please retry.")

                    continue

                audio_path = (
                    RECORDING_DIR /
                    f"{recording_id}.wav"
                )

                sf.write(
                    audio_path,
                    audio,
                    16000
                )

                features = extract_features(
                    expected,
                    spoken
                )

                record = {

                    "recording_id": recording_id,

                    "line_id": line_id,

                    "expected_text": expected,

                    "spoken_text": spoken,

                    "label": label,

                    "category": category,

                    "source": "real_recording",

                    "audio_file": str(
                        audio_path.relative_to(ROOT)
                    ),

                    "duration": len(audio) / 16000,

                    "transcription_latency": latency

                }

                for name, value in zip(
                    FEATURE_NAMES,
                    features
                ):

                    record[name] = float(value)

                writer.writerow(record)

                file.flush()

                completed_ids.add(recording_id)

                print("Recording saved!")

                break

    print("\nData collection complete!")


if __name__ == "__main__":

    main()
