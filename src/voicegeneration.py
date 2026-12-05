
from kokoro_onnx import Kokoro
import sounddevice as sd
import soundfile as sf
from pathlib import Path
import hashlib
import json
import time


ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "data" / "audio_cache"


VOICES = {
    "1": ("American Male - Michael", "am_michael", "en-us"),
    "2": ("American Male - Adam", "am_adam", "en-us"),
    "3": ("American Male - Fenrir", "am_fenrir", "en-us"),
    "4": ("American Female - Heart", "af_heart", "en-us"),
    "5": ("American Female - Bella", "af_bella", "en-us"),
    "6": ("American Female - Sarah", "af_sarah", "en-us"),
    "7": ("British Male - George", "bm_george", "en-gb"),
    "8": ("British Male - Lewis", "bm_lewis", "en-gb"),
    "9": ("British Female - Emma", "bf_emma", "en-gb"),
    "10": ("British Female - Isabella", "bf_isabella", "en-gb")
}


class VoiceGenerator:

    def __init__(self):

        CACHE_DIR.mkdir(parents=True, exist_ok=True)

        print("Loading Kokoro voice model...")

        self.model = Kokoro(
            str(ROOT / "models/kokoro/kokoro-v1.0.onnx"),
            str(ROOT / "models/kokoro/voices-v1.0.bin")
        )

        print("Kokoro is ready!")

    def select_voice(self, character):

        print(f"\nChoose a voice for {character}:")

        for number, settings in VOICES.items():
            print(f"{number}. {settings[0]}")

        while True:
            choice = input("Select voice: ").strip()

            if choice in VOICES:
                name, voice, language = VOICES[choice]

                print(f"Selected: {name}")

                return voice, language

            print("Invalid choice. Try again.")

    def generate(
        self,
        text,
        voice="am_michael",
        speed=1.0,
        language="en-us"
    ):

        settings = {
            "text": text,
            "voice": voice,
            "speed": speed,
            "language": language
        }

        cache_key = hashlib.sha256(
            json.dumps(settings, sort_keys=True).encode()
        ).hexdigest()

        file_path = CACHE_DIR / f"{cache_key}.wav"

        if file_path.exists():
            print("Using cached audio.")
            return file_path

        start = time.perf_counter()

        samples, sample_rate = self.model.create(
            text,
            voice=voice,
            speed=speed,
            lang=language
        )

        sf.write(file_path, samples, sample_rate)

        latency = time.perf_counter() - start

        print(f"Voice generation: {latency:.2f} seconds")

        return file_path

    def play(self, file_path):

        samples, sample_rate = sf.read(
            file_path,
            dtype="float32"
        )

        sd.play(samples, sample_rate)
        sd.wait()
