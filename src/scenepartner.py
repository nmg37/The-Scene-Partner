
from scriptreader import load_script, get_characters
from speechrecognition import SpeechRecognizer
from difflib import SequenceMatcher
import subprocess
import re
import time
from voicegeneration import VoiceGenerator


def normalize_text(text):
    text = text.lower()
    text = re.sub(r"[^\w\s]", "", text)
    return " ".join(text.split())


def calculate_similarity(expected, actual):
    expected = normalize_text(expected)
    actual = normalize_text(actual)

    return SequenceMatcher(
        None, expected, actual
    ).ratio()

def get_ending_cue(text):
    words = normalize_text(text).split()

    # Use the final five words as the initial cue.
    return " ".join(words[-5:])


def calculate_cue_similarity(expected, actual):

    cue = get_ending_cue(expected)
    cue_words = cue.split()

    actual_words = normalize_text(actual).split()

    if not actual_words:
        return 0.0

    actual_ending = " ".join(
        actual_words[-len(cue_words):]
    )

    return calculate_similarity(cue, actual_ending)


def cue_recognized(expected, actual):

    full_score = calculate_similarity(expected, actual)
    cue_score = calculate_cue_similarity(expected, actual)

    print(f"Full-line similarity: {full_score:.2%}")
    print(f"Ending-cue similarity: {cue_score:.2%}")

    if cue_score >= 0.90:
        return True

    if full_score >= 0.75 and cue_score >= 0.65:
        return True

    return False



def speak(text):
    subprocess.run(["say", "-v", "Alex", text])


def run_scene():

    dialogue = load_script("data/scriptexample.txt")
    characters = get_characters(dialogue)

    print("\nWelcome to ScenePartner AI!")
    print("Available characters:", characters)

    user_character = input(
        "Which character are you playing? "
    ).strip().upper()

    if user_character not in characters:
        print("Character not found.")
        return

    recognizer = SpeechRecognizer()

    voice_generator = VoiceGenerator()

    character_voices = {}

    for character in characters:

        if character != user_character:

            character_voices[character] = (
                voice_generator.select_voice(character)
            )

    prepared_audio = {}

    print("\nPreparing your scene partner's dialogue...")

    preparation_start = time.perf_counter()

    for index, line in enumerate(dialogue):

        character = line["character"]
        text = line["text"]

        if character != user_character:

            voice, language = character_voices[character]

            # Remove dramatic pause annotations.
            clean_text = re.sub(
                r"^\[pause=\d+(?:\.\d+)?\]\s*",
                "",
                text
            )

            prepared_audio[index] = voice_generator.generate(
                clean_text,
                voice=voice,
                language=language
            )

    print(
        f"\nAudio preparation completed in "
        f"{time.perf_counter() - preparation_start:.2f} seconds."
    )


    
    print("\nYou are playing:", user_character)

    while True:
        try:
            start_delay = int(
                input("Preparation time (0-60 seconds): ")
                or "0"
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


    for index, line in enumerate(dialogue):

        character = line["character"]
        text = line["text"]

        if character != user_character:

            print(f"\n{character}: {text}")

            pause_match = re.match(
                r"^\[pause=(\d+(?:\.\d+)?)\]\s*",
                text
            )

            if pause_match:

                pause_duration = float(pause_match.group(1))

                print(f"Dramatic pause: {pause_duration}s")

                time.sleep(pause_duration)

            voice_generator.play(prepared_audio[index])


        else:

            print(f"\nYOUR LINE ({character}):")
            print(text)

            
            accumulated_text = ""

            while True:

                audio = recognizer.record_with_silero()

                if len(audio) == 0:
                    print("No speech detected. Still listening.")
                    continue

                spoken_text = recognizer.transcribe(audio)

                if not spoken_text.strip():
                    continue

                accumulated_text = (
                    accumulated_text + " " + spoken_text
                ).strip()

                print("You said:", spoken_text)
                print("Complete dialogue:", accumulated_text)

                if cue_recognized(text, accumulated_text):
                    print("Cue recognized!")
                    break

                print("Waiting for your ending cue...")


    print("\nScene complete!")


if __name__ == "__main__":
    run_scene()
