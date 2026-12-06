
from scriptreader import load_script, get_characters
from speechrecognition import SpeechRecognizer
from voicegeneration import VoiceGenerator
from cuedetector import LiveCueDetector

import re
import time


def select_detection_mode():

    print("\nCue detection modes:")

    print("1. Balanced - Synthetic + real trained ML")
    print("2. Responsive - Real-data trained ML")
    print("3. Classic - Original similarity rules")

    modes = {
        "1": "balanced",
        "2": "responsive",
        "3": "classic"
    }

    while True:

        choice = input(
            "Select cue detection mode (1-3) [1]: "
        ).strip() or "1"

        if choice in modes:
            return modes[choice]

        print("Please enter 1, 2, or 3.")


def select_threshold():

    print("\nResponse sensitivity:")

    print("Lower threshold = more responsive")
    print("Higher threshold = more patient")
    print("0.5 = evaluated model default")

    while True:

        try:

            threshold = float(

                input(
                    "Threshold (0.1-0.9) [0.5]: "
                ).strip() or "0.5"

            )

            if 0.1 <= threshold <= 0.9:

                return threshold

            print("Enter a value between 0.1 and 0.9.")

        except ValueError:

            print("Please enter a valid number.")


def clean_dialogue(text):

    return re.sub(
        r"^\[pause=\d+(?:\.\d+)?\]\s*",
        "",
        text
    )


def run_scene():

    dialogue = load_script(
        "data/scriptexample.txt"
    )

    characters = get_characters(dialogue)

    print("\nWelcome to ScenePartner AI!")

    print("Available characters:", characters)

    user_character = input(
        "Which character are you playing? "
    ).strip().upper()

    if user_character not in characters:

        print("Character not found.")

        return

    # Configure the trained cue detector.

    mode = select_detection_mode()

    if mode == "classic":

        threshold = 0.5

    else:

        threshold = select_threshold()

    detector = LiveCueDetector(

        mode=mode,

        threshold=threshold

    )

    recognizer = SpeechRecognizer()

    voice_generator = VoiceGenerator()

    character_voices = {}

    # Assign voices to AI characters.

    for character in characters:

        if character != user_character:

            character_voices[character] = (
                voice_generator.select_voice(character)
            )

    # Generate and cache AI dialogue before rehearsal.

    prepared_audio = {}

    print("\nPreparing your scene partner's dialogue...")

    preparation_start = time.perf_counter()

    for index, line in enumerate(dialogue):

        character = line["character"]

        text = line["text"]

        if character != user_character:

            voice, language = character_voices[character]

            clean_text = clean_dialogue(text)

            prepared_audio[index] = voice_generator.generate(

                clean_text,

                voice=voice,

                language=language

            )

    print(

        f"\nAudio preparation completed in "

        f"{time.perf_counter() - preparation_start:.2f} seconds."

    )

    # Display rehearsal settings.

    print("\nYou are playing:", user_character)

    print("Cue detection mode:", mode.capitalize())

    if mode != "classic":

        print("Response threshold:", threshold)

    # Preparation countdown.

    while True:

        try:

            start_delay = int(

                input(
                    "Preparation time (0-60 seconds): "
                ) or "0"

            )

            if 0 <= start_delay <= 60:

                break

            print("Please enter a number from 0 to 60.")

        except ValueError:

            print("Please enter a whole number.")

    print("\nGet into position!")

    for remaining in range(start_delay, 0, -1):

        print(f"Starting in {remaining}...")

        time.sleep(1)

    print("Let's begin!\n")

    # Track live rehearsal statistics.

    recognized_cues = 0

    total_attempts = 0

    inference_times = []

    scene_start = time.perf_counter()

    # Main scene loop.

    for index, line in enumerate(dialogue):

        character = line["character"]

        text = line["text"]

        clean_text = clean_dialogue(text)

        # AI character's turn.

        if character != user_character:

            print(f"\n{character}: {clean_text}")

            pause_match = re.match(

                r"^\[pause=(\d+(?:\.\d+)?)\]\s*",

                text

            )

            if pause_match:

                pause_duration = float(
                    pause_match.group(1)
                )

                print(
                    f"Dramatic pause: {pause_duration}s"
                )

                time.sleep(pause_duration)

            voice_generator.play(
                prepared_audio[index]
            )

        # Human actor's turn.

        else:

            print(f"\nYOUR LINE ({character}):")

            print(clean_text)

            accumulated_text = ""

            while True:

                audio = recognizer.record_with_silero()

                if len(audio) == 0:

                    print(
                        "No speech detected. Still listening."
                    )

                    continue

                spoken_text = recognizer.transcribe(audio)

                if not spoken_text.strip():

                    continue

                accumulated_text = (

                    accumulated_text + " " + spoken_text

                ).strip()

                print("You said:", spoken_text)

                print(
                    "Complete dialogue:",
                    accumulated_text
                )

                total_attempts += 1

                # Real-time ML inference.

                inference_start = time.perf_counter()

                respond, probability = detector.predict(

                    clean_text,

                    accumulated_text

                )

                inference_time = (

                    time.perf_counter() - inference_start

                ) * 1000

                inference_times.append(inference_time)

                if probability is not None:

                    print(
                        f"ML cue score: {probability:.2%}"
                    )

                    print(
                        f"Response threshold: {threshold:.2%}"
                    )

                print(
                    f"Cue processing time: {inference_time:.3f} ms"
                )

                if respond:

                    print("Cue recognized!")

                    recognized_cues += 1

                    break

                print("Waiting for your ending cue...")

    # Display rehearsal summary.

    scene_duration = (
        time.perf_counter() - scene_start
    )

    print("\n" + "=" * 50)

    print("SCENE COMPLETE!")

    print("=" * 50)

    print(f"Cue detection mode: {mode.capitalize()}")

    print(f"Recognized cues: {recognized_cues}")

    print(f"Total cue evaluations: {total_attempts}")

    print(
        f"Scene duration: {scene_duration:.2f} seconds"
    )

    if inference_times:

        mean_time = (

            sum(inference_times)

            / len(inference_times)

        )

        print(

            f"Average cue processing time: "

            f"{mean_time:.3f} ms"

        )

        print(

            f"Maximum cue processing time: "

            f"{max(inference_times):.3f} ms"

        )


if __name__ == "__main__":

    run_scene()
