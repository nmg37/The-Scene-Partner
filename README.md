# The Scene Partner

An interactive scene partner for actors.

## What it Does

The Scene Partner is a machine learning application designed
to help actors prepare for auditions, self-tapes, rehearsals,
and scene readings without requiring another person to read
opposite them. Users can upload a script, select their character,
and provide descriptions and acting directions for their virtual
scene partner. The application listens to the actor, transcribes
their dialogue, and uses a trained neural network to determine
when they have completed their line before responding with
emotionally directed synthetic speech.

## Motivation

As both an actor and an electrical and computer engineering
student, I wanted to explore how emerging technology could
support actors without replacing the creative work they do.

One of the most frustrating aspects of preparing for an audition
is finding someone who is available to read opposite you.
Preexisting readers require actors to work around
predetermined timing, which makes it difficult to experiment
with pacing, dramatic pauses, and emotional choices.

I wanted to develop a system that responds to the actor rather
than requiring the actor to respond to the system.

The central machine learning question is whether a lightweight
neural network can recognize dialogue completion under
imperfect speech recognition and different acting conditions
while maintaining sufficiently low latency for a live scene.

## Quick Start

See SETUP.md for installation and model configuration.

From the project directory:

    source .venv/bin/activate
    python -u src/app.py

1. Upload a text file containing your script.
2. Select the character you will be playing.
3. Select a voice mode.
4. Describe your scene partner's voice and acting direction.
5. Select your preferred cue detection mode and sensitivity.
6. Prepare the dialogue and begin the reading.

A sample scene from Little Women is included in
data/scriptexample.txt.

Scripts follow the format:

    CHARACTER: Dialogue
    OTHER CHARACTER: Dialogue

## System Architecture

    Microphone
        |
    Silero Voice Activity Detection
        |
    Whisper Speech Recognition
        |
    Transcript Accumulation
        |
    Dialogue Feature Extraction
        |
    Trained Neural Cue Detector
        |
    Cue Completion Decision
        |
    Qwen / Kokoro Dialogue Playback

The application integrates multiple pretrained models with a
custom trained binary classification network.

Dialogue is generated and cached before the reading to avoid
performing expensive speech generation between actors' lines.

### Speech Recognition

Silero VAD identifies speech and silence within the microphone
audio. Faster Whisper base.en converts recorded speech into
text using CPU INT8 inference.

Transcriptions are accumulated across speech segments so that
dramatic pauses do not automatically trigger the next line.

### Cue Detection

The central trained model is a multilayer perceptron with
nine input features, two hidden layers of 16 and 8 neurons,
and a single output logit.

The nine features describe relationships between the expected
dialogue and the actor's transcribed dialogue:

- Full text similarity
- Ending similarity
- Word coverage
- Length ratio
- Final word match
- Ending phrase presence
- Ending word coverage
- Ordered word similarity
- Prefix similarity

The selected model contains 305 trainable parameters.

Training uses binary cross-entropy with logits, Adam
optimization, dropout, L2 weight decay, early stopping,
and standardized input features.

The output is transformed using a sigmoid function.
The application compares the resulting completion score
against a configurable threshold.

### Voice Generation

Qwen3-TTS VoiceDesign generates dialogue using natural
language descriptions of the character and acting direction.

Reference-conditioned Qwen generation was also investigated
as an approach to improving speaker consistency.

Kokoro provides a more lightweight speech synthesis option.

Generated audio is cached using a SHA-256 hash incorporating
the dialogue, model, voice direction, and reference information.

## Original Dataset

I constructed two complementary datasets.

### Synthetic Dialogue Dataset

- 60 original dialogue lines
- 2,042 labeled examples
- 1,426 training examples
- 319 validation examples
- 297 test examples

Examples include complete dialogue, skipped words,
repetition, hesitation, incomplete dialogue, filler words,
and unrelated speech.

The synthetic examples were constructed using systematic
text transformations rather than recorded audio.

### Original Acted Speech Dataset

- 115 original audio recordings
- 20 unique dialogue lines
- Approximately 11.33 minutes of audio
- One human performer
- 16 kHz mono recordings

The six performance categories are:

- Complete dialogue
- Incomplete dialogue
- Skipped beginning
- Hesitation
- Quiet complete dialogue
- Paraphrased complete dialogue

The recordings were performed by me specifically for this
project to investigate cue detection under acting conditions.

The real dataset was divided into 71 training examples,
22 validation examples, and 22 held-out test examples.

Both datasets were partitioned by original dialogue line
rather than randomly splitting individual transformed examples.
This prevents variations of the same original line from
appearing across different partitions within a dataset.

Raw recordings and processed datasets are included in data/.

## Evaluation

### Baseline Comparisons

The original cue detection approaches were compared using
synthetic test data and real validation recordings.

| Model | Synthetic test accuracy | Real validation accuracy |
|---|---:|---:|
| Rule-based | 91.58% | 81.82% |
| Logistic regression | 100% | 90.91% |
| Original MLP | 100% | 95.45% |

The difference between synthetic and real performance
demonstrates why evaluating on actual human speech is
important.

### Hyperparameter Tuning

Three MLP configurations were evaluated on synthetic
validation data.

| Configuration | Accuracy | F1 | Best epoch |
|---|---:|---:|---:|
| Small | 100% | 1.000 | 118 |
| Medium | 100% | 1.000 | 69 |
| Large | 100% | 1.000 | 59 |

The smallest configuration was selected because larger
networks did not improve validation classification
performance.

![Training curves](docs/results/MLP_small_loss.png)

### Ablation Study

Two independent methodological decisions were investigated:

1. Whether to supplement synthetic training data with real
   acted speech examples.
2. Whether acoustic features improve a text-based classifier
   trained on real acting recordings.

| Model | Training examples | Features | Validation accuracy | F1 |
|---|---:|---:|---:|---:|
| A1: Synthetic only | 1426 | 9 | 90.91% | 0.923 |
| A2: Synthetic + real | 1497 | 9 | 95.45% | 0.966 |
| B1: Real text only | 71 | 9 | 90.91% | 0.933 |
| B2: Real text + audio | 71 | 17 | 86.36% | 0.903 |

The addition of real training examples improved validation
performance relative to A1.

Adding eight acoustic features did not improve validation
performance relative to B1. This result may reflect the
limited dataset size, noisy acoustic measurements, and
the increased input dimensionality.

![Ablation comparison](docs/results/ablation_comparison.png)

### Model Selection

A2 was selected as the default deployment model before
evaluating the held-out real test set.

It achieved 100% recall and 95.45% accuracy on real
validation data.

From an acting perspective, missed cues can force the actor
to repeat dialogue and disrupt emotional continuity.
Consequently, high recall was prioritized during model
selection.

### Held-Out Real Test Results

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Rule-based | 86.36% | 100% | 78.57% | 0.880 |
| Logistic | 77.27% | 100% | 64.29% | 0.783 |
| Original MLP | 77.27% | 100% | 64.29% | 0.783 |
| A1 | 77.27% | 100% | 64.29% | 0.783 |
| A2 | 77.27% | 100% | 64.29% | 0.783 |
| B1 | 90.91% | 87.50% | 100% | 0.933 |
| B2 | 86.36% | 82.35% | 100% | 0.903 |

The selected A2 model did not generalize as well to the
held-out real recordings as its validation results suggested.

B1 achieved the strongest held-out performance but produced
two false positives. A2 produced no false positives and
five false negatives.

B1 is available as an alternative responsive cue detection
mode. Its test performance should be treated as exploratory
rather than as an independently validated model selection.

![Final model comparison](docs/results/final_model_comparison.png)

### Error Analysis

The selected model was particularly challenged by paraphrased
dialogue and transcription errors involving short lines.

For example, a change from "You knew?" to "You know?"
can substantially alter text similarity despite being
recognizable to a human scene partner.

This highlights a limitation of lexical features: they
do not necessarily capture semantic equivalence.

![Category accuracy](docs/results/final_selected_category_accuracy.png)

![Confusion matrix](docs/results/final_A2_synthetic_plus_real_confusion.png)

Detailed predictions and misclassified examples are available
in docs/results/.

### Computational Efficiency

Median classifier inference times:

| Model | Median latency |
|---|---:|
| Rule-based | 0.1480 ms |
| Logistic regression | 0.1536 ms |
| Original MLP | 0.1156 ms |

These measurements concern classifier processing, not
total end-to-end response latency.

Live testing with the selected A2 classifier, Silero,
Whisper, and generated dialogue successfully completed
all six actor cues in the sample scene.

Speech recognition, endpoint detection, and audio playback
remain the primary contributors to perceived response time.

## Development Iterations

The application progressed through several iterations:

1. Fixed-duration recording and text similarity.
2. Energy-based speech detection and ending-cue similarity.
3. Neural voice activity detection and transcript accumulation.
4. Custom neural cue detection trained on synthetic data.
5. Original acted speech collection and controlled experiments.
6. Expressive neural speech generation and audio caching.
7. Interactive desktop interface and live scene testing.

The full experiment history is documented in
docs/experiment_log.md.

## Limitations and Future Work

The original speech dataset contains only one performer.
Additional recordings from actors with different accents,
speaking styles, and emotional approaches would improve
the validity of the evaluation.

The held-out test set contains only 22 recordings, so the
reported results should not be interpreted as broad
population-level performance.

Paraphrased dialogue remains particularly challenging.
Future work could investigate semantic embeddings in
addition to lexical similarity features.

Still, the voice is slightly robotics, so future work
can be done on making the voice sound significantly more
natural.

Independent expressive speech generation can also produce
inconsistent speaker identities across dialogue lines.
Reference conditioning and continuous generation were
investigated, but neither fully resolved the trade-off
between expressive quality and consistency.

The current application processes turns sequentially.
Future versions could explore interruptions, overlapping
dialogue, and continuous listening.

## Repository Structure

- src/app.py: Desktop application
- src/scenepartner.py: Terminal-based scene reader
- src/scriptreader.py: Script parsing
- src/speechrecognition.py: Speech recognition and VAD
- src/featureextraction.py: Dialogue comparison features
- src/datasetgeneration.py: Synthetic dataset generation
- src/collectdata.py: Original speech collection
- src/trainmodel.py: Model architecture and training
- src/acousticfeatures.py: Acoustic feature extraction
- src/ablationstudy.py: Controlled ablation experiments
- src/evaluatemodel.py: Initial evaluation
- src/finalevaluation.py: Held-out evaluation
- src/cuedetector.py: Live classifier inference
- src/qwenvoice.py: Expressive speech generation
- src/voicegeneration.py: Lightweight speech generation
- data/: Scripts, recordings, and processed datasets
- models/: Trained cue detection model weights and scalers
- docs/results/: Experimental results and figures

## Research Connections

This project builds upon research in speech recognition
and controllable speech synthesis, applying these
technologies to interactive performance.

- Radford et al. (2023). Robust Speech Recognition via
  Large-Scale Weak Supervision.
  https://proceedings.mlr.press/v202/radford23a.html

- Qwen3-TTS Technical Report (2026).
  https://arxiv.org/abs/2601.15621
  
## Existing Scene Reading Technologies
There are several existing applications designed to help
actors prepare for auditions and learn their lines.
However, many existing approaches still require a
significant amount of preparation from the actor or
limit the actor's ability to experiment with their
performance.

For example, coldRead requires actors to record dialogue
before using its cue recognition functionality. This
can be particularly time consuming when preparing for
multiple auditions with relatively short deadlines.

Other apps, including certain playback modes in
Script Rehearser, rely on predetermined time intervals
between lines rather than actively determining when the
actor has finished speaking.

This makes it difficult for actors to experiment with
pacing, dramatic pauses, and emotional choices because
they are essentially adjusting their performance to
accommodate the technology rather than having the
technology accommodate their performance.

### Related Applications

- coldRead
  https://apps.apple.com/us/app/coldread/id1264354117

- Script Rehearser
  https://apps.apple.com/us/app/script-rehearser/id1441908800

- ActOnCue
  https://actoncue.com/app

## Video Links

- Demo video: https://youtu.be/yGx79FiFQLo?is=Ap1AC3r3wwj2UYsz
- Technical walkthrough: https://youtu.be/QGhzYzMQtGI?is=lTVN_S29DS1_e1ij


## Author

Nina Ganeshan

Duke University

Individual Machine Learning Final Project

See ATTRIBUTION.md for pretrained model credits,
software dependencies, and AI-assisted development disclosures.
