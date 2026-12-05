
from scriptreader import load_script, get_characters
from speechrecognition import SpeechRecognizer
from difflib import SequenceMatcher
import subprocess
import re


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

    print("\nYou are playing:", user_character)
    print("Let's begin!\n")

    for line in dialogue:

        character = line["character"]
        text = line["text"]

        if character != user_character:

            print(f"\n{character}: {text}")
            speak(text)

        else:

            print(f"\nYOUR LINE ({character}):")
            print(text)

            duration = max(5, len(text.split()) / 2 + 2)

            while True:

                audio = recognizer.record_audio(
                    duration=duration
                )

                spoken_text = recognizer.transcribe(audio)

                similarity = calculate_similarity(
                    text, spoken_text
                )

                print("You said:", spoken_text)
                print(f"Similarity: {similarity:.2%}")

                if similarity >= 0.75:
                    print("Cue recognized!")
                    break

                print("Line not recognized. Try again.")

    print("\nScene complete!")


if __name__ == "__main__":
    run_scene()
