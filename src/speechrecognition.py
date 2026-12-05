
import sounddevice as sd
import numpy as np
from faster_whisper import WhisperModel
import time


SAMPLE_RATE = 16000


class SpeechRecognizer:

    def __init__(self):
        print("Loading Whisper model...")

        self.model = WhisperModel(
            "base.en",
            device="cpu",
            compute_type="int8"
        )

        print("Whisper is ready!")

    def record_audio(self, duration=5):

        print("Listening...")

        audio = sd.rec(
            int(duration * SAMPLE_RATE),
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32"
        )

        sd.wait()

        print("Recording complete.")

        return audio.flatten()

    def transcribe(self, audio):

        start_time = time.perf_counter()

        segments, info = self.model.transcribe(
            audio,
            language="en",
            beam_size=5
        )

        text = " ".join(
            segment.text.strip()
            for segment in segments
        )

        latency = time.perf_counter() - start_time

        print(f"Transcription time: {latency:.2f} seconds")

        return text


if __name__ == "__main__":

    recognizer = SpeechRecognizer()

    input("Press Enter when ready to speak...")

    audio = recognizer.record_audio(duration=5)

    text = recognizer.transcribe(audio)

    print("\nYOU SAID:")
    print(text)
