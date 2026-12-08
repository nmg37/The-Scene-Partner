# Setup Instructions

## Tested Environment

The Scene Partner was developed and tested on an Apple
Silicon MacBook Air with 8 GB of unified memory.

The main application uses Python 3.13.

Qwen speech generation uses a separate Python 3.11
environment with MLX-Audio.

The expressive speech generation configuration is
specific to Apple Silicon macOS. Other platforms have
not been tested.

## 1. Download the Repository

Clone the repository from GitHub or download its ZIP file.

Open a terminal in the project directory.

## 2. Create the Main Python Environment

    python3.13 -m venv .venv
    source .venv/bin/activate
    python -m pip install --upgrade pip
    python -m pip install -r requirements.txt

Verify the primary dependencies:

    python -c "import torch, sounddevice, faster_whisper, sklearn"

Verify Tkinter:

    python -m tkinter

If Tkinter is unavailable, install a Python distribution
with Tcl/Tk support.

## 3. Configure Qwen Speech Generation

Install an Apple Silicon-compatible Conda distribution
if Conda is not already available.

Create the separate environment:

    conda create -n scenepartner-qwen python=3.11 -y
    conda run -n scenepartner-qwen python -m pip install -r requirements-qwen.txt

Set the path to the Qwen environment's Python executable:

    export QWEN_PYTHON="$(conda run -n scenepartner-qwen python -c 'import sys; print(sys.executable)')"

Verify the installation:

    "$QWEN_PYTHON" -m mlx_audio.tts.generate --help

This environment is kept separate from the main application
to avoid dependency conflicts.

The environment variable must be available in the terminal
used to launch the application.

## 4. Model Files

### Cue Detection

The trained cue detection model weights and feature scalers
are included in models/cue_detector/.

Retraining is not required to run the application.

### Whisper and Silero

The speech recognition and voice activity detection models
are loaded through their respective Python libraries.

Initial model loading may require an internet connection
to download pretrained model files.

### Qwen

The expressive voice models are:

    mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-4bit

    mlx-community/Qwen3-TTS-12Hz-0.6B-Base-4bit

These models are loaded through MLX-Audio.

The initial download and generation process can require
substantial memory, storage, and preparation time.

### Kokoro

Kokoro is an optional lightweight speech synthesis mode.

The required pretrained ONNX model and voice assets are
not committed to this repository.

Download the following model and voice files from
the Kokoro-ONNX project:

https://github.com/thewh1teagle/kokoro-onnx/releases

Place them at these exact locations:

    models/kokoro/kokoro-v1.0.onnx
    models/kokoro/voices-v1.0.bin

Create the models/kokoro directory if necessary.

## 5. Microphone Access

In macOS System Settings, open Privacy & Security
and enable microphone access for the terminal or IDE
used to launch the application.

## 6. Run the Application

Activate the main environment:

    source .venv/bin/activate

Launch:

    python -u src/app.py

Upload a script and select the desired character,
voice settings, and cue detection mode.

Use data/scriptexample.txt to test the sample scene.

## 7. Reproduce the Machine Learning Experiments

The processed training datasets and original recordings
are included in data/.

The following scripts contain the principal experiment
implementations:

- src/datasetgeneration.py
- src/trainmodel.py
- src/evaluatemodel.py
- src/acousticfeatures.py
- src/ablationstudy.py
- src/finalevaluation.py

The original recordings were created using
src/collectdata.py. Rerunning data collection is not
necessary to evaluate the included dataset.

Saved model checkpoints and experimental results are
included so that training does not have to be repeated
to inspect the original results.

See docs/experiment_log.md for the experimental progression.

## 8. Troubleshooting

### Missing Python packages

Confirm the main virtual environment is activated:

    which python

    python -m pip check

### Missing Qwen environment

Confirm that QWEN_PYTHON points to the executable
containing MLX-Audio:

    echo "$QWEN_PYTHON"

### Slow dialogue preparation

Qwen generation is computationally expensive.
Previously generated audio is cached in data/audio_cache/.

The first preparation of a new scene or voice configuration
will generally be slower than subsequent readings.

### Memory limitations

Close unnecessary applications before generating Qwen audio.
The lightweight voice option may be preferable on systems
with limited available memory.

### Microphone not responding

Verify microphone permissions and the selected macOS
input device.

## Reproducibility Note

requirements.txt and requirements-qwen.txt record the
direct dependency versions from the development environment.

A fresh installation on another computer has not yet been
independently verified. Compatibility may differ depending
on operating system, Python distribution, and hardware.
