
from pathlib import Path
import re


def parse_script(script_text):
    dialogue = []

    for line in script_text.splitlines():
        line = line.strip()

        if not line:
            continue

        match = re.match(r"^([A-Za-z][A-Za-z0-9_ '\-]*):\s*(.+)$", line)

        if match:
            character = match.group(1).strip().upper()
            text = match.group(2).strip()

            dialogue.append({
                "character": character,
                "text": text
            })

    return dialogue


def get_characters(dialogue):
    return list(dict.fromkeys(
        line["character"] for line in dialogue
    ))


def load_script(file_path):
    script_text = Path(file_path).read_text(encoding="utf-8")
    return parse_script(script_text)


if __name__ == "__main__":
    dialogue = load_script("data/scriptexample.txt")

    print("CHARACTERS:")
    print(get_characters(dialogue))

    print("\nPARSED SCRIPT:")

    for line in dialogue:
        print(line)
