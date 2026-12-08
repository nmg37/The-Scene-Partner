import os

import hashlib
import json
import subprocess
import time
import shutil
import tempfile

from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent

CACHE_DIR = ROOT / "data/audio_cache/qwen"

CACHE_DIR.mkdir(parents=True, exist_ok=True)

MODEL = "mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-4bit"
BASE_MODEL = "mlx-community/Qwen3-TTS-12Hz-0.6B-Base-4bit"

ENVIRONMENT = "scenepartner-qwen"


class QwenVoiceGenerator:

    def __init__(self):

        print("Qwen expressive voice generator ready!")

    
    def generate(
        self,
        text,
        direction,
        ref_audio=None,
        ref_text=None,
        force=False
    ):

        model = BASE_MODEL if ref_audio else MODEL

        reference_hash = None

        if ref_audio:
            reference_hash = hashlib.sha256(
                Path(ref_audio).read_bytes()
            ).hexdigest()

        cache_data = json.dumps({
            "model": model,
            "text": text,
            "direction": direction,
            "reference": reference_hash,
            "reference_text": ref_text
        }, sort_keys=True)

        cache_key = hashlib.sha256(
            cache_data.encode()
        ).hexdigest()

        audio_path = CACHE_DIR / f"{cache_key}.wav"

        if audio_path.exists() and not force:
            print("Using cached Qwen audio.")
            return audio_path

        print("\nGenerating expressive dialogue...")

        start = time.perf_counter()

        with tempfile.TemporaryDirectory() as temp:

            prefix = Path(temp) / "speech"

            command = [
                os.environ.get(
                    "QWEN_PYTHON",
                    "/opt/miniconda3/envs/scenepartner-qwen/bin/python"
                ),
                "-m",
                "mlx_audio.tts.generate",
                "--model", model,
                "--text", text,
                "--file_prefix", str(prefix)
            ]

            if ref_audio:

                command.extend([
                    "--ref_audio", str(ref_audio),
                    "--ref_text", ref_text
                ])

            else:

                command.extend([
                    "--instruct", direction
                ])

            subprocess.run(
                command,
                cwd=str(ROOT),
                check=True
            )

            generated_files = sorted(
                Path(temp).glob("speech*.wav")
            )

            if len(generated_files) != 1:

                raise RuntimeError(
                    "Expected one generated WAV file."
                )

            shutil.move(
                str(generated_files[0]),
                str(audio_path)
            )

        elapsed = time.perf_counter() - start

        print(
            f"Qwen generation time: {elapsed:.2f}s"
        )

        return audio_path


    def play(self, audio_path):

        subprocess.run(

            ["afplay", str(audio_path)],

            check=True

        )


if __name__ == "__main__":

    generator = QwenVoiceGenerator()

    direction = (
        "A British male actor in his early twenties "
        "with a youthful, grounded speaking voice. "
        "Nervous, frustrated and afraid of rejection. "
        "Clear, supported vocal projection and natural "
        "conversational pacing. Emotionally honest "
        "and spontaneous. Not seductive, not whispering, "
        "not overly breathy."
    )

    text = (
        "I only loved you all the more. "
        "I worked hard to please you, "
        "and I waited because I hoped you'd love me."
    )

    audio = generator.generate(
        text,
        direction
    )

    generator.play(audio)
