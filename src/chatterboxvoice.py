
import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import torch
import torchaudio as ta
from chatterbox.tts import ChatterboxTTS
import subprocess
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent

device = "mps" if torch.backends.mps.is_available() else "cpu"

print("Using device:", device)
print("Loading...")

model = ChatterboxTTS.from_pretrained(device=device)

print("ready!")

text = (
    "I've loved you ever since I've known you, Jo. "
    "Couldn't help it. You've been so good to me."
)

start = time.perf_counter()

audio = model.generate(
    text,
    exaggeration=0.7,
    cfg_weight=0.3
)

print(
    f"Generation time: "
    f"{time.perf_counter() - start:.2f} seconds"
)

output = ROOT / "data/chatterbox_test.wav"

ta.save(str(output), audio.cpu(), model.sr)

subprocess.run(["afplay", str(output)])
