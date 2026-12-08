
from scriptreader import load_script, get_characters
from speechrecognition import SpeechRecognizer
from voicegeneration import VoiceGenerator
from cuedetector import LiveCueDetector
from qwenvoice import QwenVoiceGenerator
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


def select_voice_engine():

    print("\nVoice generation engines:")
    print("1. Expressive - Qwen3-TTS")
    print("2. Lightweight - Kokoro")

    while True:

        choice = input(
            "Select voice engine (1-2) [1]: "
        ).strip() or "1"

        if choice == "1":
            return "qwen"

        if choice == "2":
            return "kokoro"

        print("Please enter 1 or 2.")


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

    engine = select_voice_engine()

    character_voices = {}
    character_directions = {}

    if engine == "qwen":

        voice_generator = QwenVoiceGenerator()

        for character in characters:

            if character != user_character:

                print(f"\nCustomize {character}:")

                description = input(
                    "Describe the character's voice: "
                ).strip()

                direction = input(
                    "Give your scene partner acting direction: "
                ).strip()

                character_directions[character] = (
                    description + ". " +
                    direction + ". " +
                    "Natural conversational speech. "
                    "Speak clearly with believable emotion. "
                    "Avoid robotic or exaggerated delivery."
                )

    else:

        voice_generator = VoiceGenerator()

        for character in characters:

            if character != user_character:

                character_voices[character] = (
                    voice_generator.select_voice(character)
                )

    # Generate and cache AI dialogue before rehearsal.

    prepared_audio = {}
    character_references = {}

    print("\nPreparing your scene partner's dialogue...")

    preparation_start = time.perf_counter()

    for index, line in enumerate(dialogue):

        character = line["character"]
        text = line["text"]

        if character != user_character:

            clean_text = clean_dialogue(text)

            if engine == "qwen":

                # Establish a reference voice using the
                # character's first scripted line.

                if character not in character_references:

                    audio_path = voice_generator.generate(
                        clean_text,
                        character_directions[character]
                    )

                    character_references[character] = {
                        "audio": audio_path,
                        "text": clean_text
                    }

                # Reuse the reference voice for subsequent
                # lines to maintain character consistency.

                else:

                    reference = character_references[character]

                    audio_path = voice_generator.generate(
                        clean_text,
                        character_directions[character],
                        ref_audio=reference["audio"],
                        ref_text=reference["text"]
                    )

                prepared_audio[index] = audio_path

            else:

                voice, language = character_voices[character]

                prepared_audio[index] = (
                    voice_generator.generate(
                        clean_text,
                        voice=voice,
                        language=language
                    )
                )

    print(
        f"\nAudio preparation completed in "
        f"{time.perf_counter() - preparation_start:.2f} seconds."
    )

    loading_start = time.perf_counter()

    recognizer = SpeechRecognizer()

    print(
        f"Speech model loading time: "
        f"{time.perf_counter() - loading_start:.2f}s"
    )

    print("Warming up cue detection model...")

    warmup_start = time.perf_counter()

    for _ in range(5):
        detector.predict(
            "I thought you would understand.",
            "I thought you would understand."
        )

    print(
        f"Model warmup completed in "
        f"{time.perf_counter() - warmup_start:.2f}s"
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

                # Reject empty transcriptions.

                if not spoken_text.strip():
                    continue

                # Reject punctuation-only transcriptions.

                if not any(c.isalnum() for c in spoken_text):
                    continue

                # Reject implausibly long transcriptions
                # relative to the recorded audio duration.

                audio_duration = len(audio) / 16000

                word_count = len(spoken_text.split())

                if word_count > max(5, audio_duration * 7):

                    print("Implausible transcription discarded.")

                    continue

                # Accumulate dialogue across pauses.

                accumulated_text = (
                    accumulated_text + " " + spoken_text
                ).strip()

                # Dynamically limit transcription history
                # based on the length of the scripted line.

                max_words = max(
                    15,
                    len(clean_text.split()) * 3
                )

                accumulated_text = " ".join(
                    accumulated_text.split()[-max_words:]
                )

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

                # Recover from corrupted transcription
                # history using the latest speech segment.

                if not respond:

                    latest_respond, latest_probability = (
                        detector.predict(
                            clean_text,
                            spoken_text
                        )
                    )

                    if latest_respond:

                        respond = True
                        probability = latest_probability

                        print(
                            "Cue recovered from latest speech segment."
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

