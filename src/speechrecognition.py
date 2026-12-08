
import sounddevice as sd
import numpy as np
from faster_whisper import WhisperModel
from silero_vad import load_silero_vad
from collections import deque
import torch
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

        print("Loading Silero VAD...")
        self.vad_model = load_silero_vad(onnx=True)

        print("Both models are ready!")

    # Version 1: Fixed-duration recording

    def record_audio(self, duration=5):

        print("Listening...")

        audio = sd.rec(
            int(duration * SAMPLE_RATE),
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32"
        )

        sd.wait()

        return audio.flatten()

    # Version 2: Energy-based voice detection

    def record_until_silence(
        self,
        silence_duration=0.5,
        threshold=0.005,
        max_duration=30,
        wait_timeout=10
    ):

        block_duration = 0.05
        block_size = int(SAMPLE_RATE * block_duration)

        audio_blocks = []
        pre_roll = deque(maxlen=6)

        speech_started = False
        silence_time = 0
        elapsed = 0

        print("Listening...")

        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            blocksize=block_size
        ) as stream:

            while elapsed < max_duration:

                block, overflow = stream.read(block_size)
                block = block.flatten().copy()

                elapsed += block_duration

                volume = np.sqrt(np.mean(block ** 2))

                if not speech_started:

                    pre_roll.append(block)

                    if volume > threshold:
                        speech_started = True
                        audio_blocks.extend(pre_roll)

                    elif elapsed >= wait_timeout:
                        break

                else:

                    audio_blocks.append(block)

                    if volume < threshold:
                        silence_time += block_duration
                    else:
                        silence_time = 0

                    if silence_time >= silence_duration:
                        break

        if not audio_blocks:
            return np.array([], dtype=np.float32)

        return np.concatenate(audio_blocks)

    # Version 3: Neural voice activity detection

    def record_with_silero(
        self,
        speech_threshold=0.4,
        silence_duration=0.45,
        max_duration=30,
        wait_timeout=10
    ):

        block_size = 512
        block_duration = block_size / SAMPLE_RATE

        audio_blocks = []
        pre_roll = deque(maxlen=24)

        speech_started = False
        silence_time = 0
        elapsed = 0

        self.vad_model.reset_states()

        print("Listening (Silero)...")

        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            blocksize=block_size
        ) as stream:

            while elapsed < max_duration:

                block, overflow = stream.read(block_size)
                block = block.flatten().copy()

                elapsed += block_duration

                tensor = torch.from_numpy(block)

                with torch.no_grad():
                    probability = self.vad_model(
                        tensor, SAMPLE_RATE
                    ).item()

                if not speech_started:

                    pre_roll.append(block)

                    if probability >= speech_threshold:

                        speech_started = True
                        audio_blocks.extend(pre_roll)

                        print("Speech detected!")

                    elif elapsed >= wait_timeout:
                        break

                else:

                    audio_blocks.append(block)

                    if probability < speech_threshold:
                        silence_time += block_duration
                    else:
                        silence_time = 0

                    if silence_time >= silence_duration:

                        print("End of speech detected!")
                        break

        if not audio_blocks:
            return np.array([], dtype=np.float32)

        audio = np.concatenate(audio_blocks)

        print(
            f"Recorded audio: "
            f"{len(audio) / SAMPLE_RATE:.2f} seconds"
        )

        return audio

    def transcribe(self, audio):

        start_time = time.perf_counter()

        segments, info = self.model.transcribe(
            audio,
            language="en",
            beam_size=5,
            condition_on_previous_text=False,
            temperature=0.0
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

    audio = recognizer.record_with_silero()

    if len(audio) > 0:
        text = recognizer.transcribe(audio)

        print("\nYOU SAID:")
        print(text)

    else:
        print("No speech detected.")
