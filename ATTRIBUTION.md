# Attribution

## Project Author

Nina Ganeshan

This project was completed individually as my Machine
Learning final project.

## Pretrained Models

### Whisper

OpenAI Whisper is used for automatic speech recognition.

Research:
Radford et al. Robust Speech Recognition via Large-Scale
Weak Supervision. ICML 2023.

https://proceedings.mlr.press/v202/radford23a.html

Implementation:
https://github.com/openai/whisper

Faster Whisper implementation:
https://github.com/SYSTRAN/faster-whisper

Whisper was used for inference rather than fine-tuned.

### Silero VAD

Silero Voice Activity Detection is used to identify speech
and silence within recorded microphone audio.

https://github.com/snakers4/silero-vad

Silero was used as a pretrained model.

### Qwen3-TTS

Qwen3-TTS is used for expressive speech synthesis and
reference-conditioned voice generation.

https://github.com/QwenLM/Qwen3-TTS

Technical report:
https://arxiv.org/abs/2601.15621

The project uses the following MLX-converted checkpoints:

https://huggingface.co/mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-4bit

https://huggingface.co/mlx-community/Qwen3-TTS-12Hz-0.6B-Base-4bit

These models were used for inference and were not trained
or fine-tuned as part of this project.

### MLX-Audio

MLX-Audio provides local speech generation on Apple
Silicon hardware.

https://github.com/Blaizzy/mlx-audio

### Kokoro

Kokoro is used as an alternative lightweight speech
synthesis model. (Qwen takes longer to load but Kokoro is much more robotic)

https://huggingface.co/hexgrad/Kokoro-82M

ONNX implementation:
https://github.com/thewh1teagle/kokoro-onnx

## Software Libraries

I use the following libraries and
standard development tools:

- PyTorch: Neural network training and inference.
- Scikit-learn: Logistic regression, standardization,
  and evaluation metrics.
- NumPy: Numerical operations and audio arrays.
- SciPy: Signal processing and resampling.
- Pandas: Dataset construction and analysis.
- Matplotlib: Experimental visualizations.
- SoundDevice: Microphone recording and audio playback.
- SoundFile: Audio file processing.
- Joblib: Feature scaler and model serialization.
- Faster Whisper and CTranslate2: Speech recognition.
- Silero VAD: Speech endpoint detection.
- MLX-Audio: Qwen speech synthesis.
- Kokoro-ONNX: Lightweight speech synthesis.
- Tkinter: Desktop graphical interface.
- Python standard library: File handling, hashing,
  threading, subprocess management, and script processing.

Direct dependency versions are listed in requirements.txt
and requirements-qwen.txt.

## Dataset Attribution

The synthetic training dataset was constructed specifically
for this project from original dialogue lines developed both
with AI assistance and from previous audition scripts I have used.

The labeled synthetic examples were produced through
programmatic transformations of these dialogue lines.

The original acted speech dataset consists of 115 recordings
performed and collected by me specifically
for this project.

The sample scene is adapted from Little Women by
Louisa May Alcott, a public-domain literary work.

Copyrighted scripts used in private application testing
are not included in my public repository.

## AI-Assisted Development

I used AI throughout the development
of this project as a coding assistant, debugging resource,
and machine learning tutor.

It assisted with generating and revising Python code,
including portions of the speech recognition pipeline,
feature extraction functions, dataset generation, neural
network training, evaluation scripts, voice generation
integration, and graphical user interface.

It also assisted with drafting project documentation.

In addition to the original programming, my role 
included identifying the problem, defining the
desired acting experience, specifying functional
requirements, collecting and performing the original
speech dataset, running experiments, inspecting outputs,
evaluating the generated performances, identifying
failures, and making decisions about the app's
behavior.

Several important development iterations arose from
problems I encountered while actually using the system. For example, 
the initial fixed-duration recording approach
interrupted natural scene pacing. Energy based recording
subsequently failed to reliably capture quiet dialogue
and sometimes recorded substantially longer than needed.
These observations motivated the integration of neural
voice activity detection and transcript accumulation. I 
also identified issues with speech recognition errors,
premature cue detection, robotic synthetic dialogue,
inconsistent voice identities, and computational latency.

I evaluated alternative speech recognition configurations,
multiple cue detection approaches, and different voice
generation strategies. Some AI-assisted suggestions did not 
work as intended. Continuous dialogue generation, for 
instance, was explored as a possible solution to speaker 
inconsistency but did not produce sufficiently reliable 
results in the full application. 

I worked through these failures by running the code,
inspecting terminal output, listening to generated
recordings, testing the application through actual scene
performances, and iterating on the implementation.

Throughout this whole process, I learned from the work
AI was assisting me with, and was able to reproduce it on my own,
 rather than blankly copying it. 

## Original Trained Model

The cue detection classifier was trained specifically
for this project using the included synthetic and real
speech datasets.

The classifier does not use pretrained cue detection weights.

The speech recognition, voice activity detection, and
speech synthesis models are separate pretrained components
integrated into the larger application.

## Project Documentation

Parts of the README, setup instructions, attribution document,
and small portions of the experimental documentation were
drafted or revised with AI assistance using the project's
recorded experimental results. Specifically the formatting 
and fixing any typos and grammar errors. 
