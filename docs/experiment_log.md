# ScenePartner AI — Experiment Log

## Experiment 1: Speech Recognition

Date: December 5, 2026

Model: Faster Whisper base.en
Hardware: Apple Silicon MacBook Air (CPU)
Compute type: INT8
Sampling rate: 16,000 Hz
Recording duration: 5 seconds

Expected:
I wanted to save you this. I thought you'd understand.

Predicted:
I wanted to save you this. I thought you'd understand.

Results:
- Transcription latency: 0.57 seconds
- Word error rate: 0% on this individual example

Limitations:
Only one recording was evaluated. Additional testing
across different speakers, emotions, speaking rates,
and recording conditions is required.

## Experiment 2: Baseline Scene Partner

Scene: Little Women, Jo and Laurie's proposal
Approach: Fixed-duration recording, Whisper base.en,
75% text similarity threshold, macOS speech synthesis.

Results:
- Scene completion: 6/6 actor turns
- First-attempt cue acceptance: 4/6 (66.7%)
- Additional attempts required: 2
- Mean transcription latency: 1.27 seconds
- Median transcription latency: 0.87 seconds

Qualitative observations:
- Unnaturally long pauses between dialogue.
- Speech recognition occasionally omitted words.
- Actor had to repeat dialogue.
- Synthetic reader voice sounded robotic.
- Fixed recording windows disrupted scene pacing.

Proposed improvements:
- Dynamic voice activity detection.
- Ending-cue recognition.
- Accumulated transcription across dramatic pauses.
- Expressive neural text-to-speech.
- Optional overlapping dialogue in future versions.

## Experiment 3: Dynamic Listening and Ending Cues

Changes:
- Energy-based voice activity detection
- Ending-cue similarity
- Accumulated transcription across speech segments

Results:
- Scene completed: 6/6 actor turns
- Median transcription latency: 0.69 seconds
- Minimum transcription latency: 0.52 seconds
- Maximum transcription latency: 7.88 seconds
- Successfully accepted dialogue below 75% full-line
  similarity when ending cues matched.
- Successfully accumulated dialogue across pauses.

Remaining issues:
- Quiet speech was occasionally missed.
- Occasional high transcription latency.
- Audio capture pauses during transcription.
- Reader voice remains unnatural.

Next iteration:
- Reduce energy threshold from 0.008 to 0.003.
- Reduce silence duration from 0.7s to 0.45s.
- Test greedy decoding instead of beam search.

## Experiment 4: Energy Threshold Optimization

Tested thresholds:
- 0.008
- 0.003
- 0.005

Observed limitations:
- Higher thresholds occasionally missed quiet speech.
- Lower thresholds caused excessively long recordings.
- At threshold 0.005, a three-word line produced
  a 9.30-second recording.
- Transcription required only 0.83 seconds.
- Cue similarity was 100%.

Design decision:
Replace fixed energy-based speech detection with
pretrained neural voice activity detection.

## Experiment: Original Acted Speech Dataset

### Objective
Evaluate cue detection under realistic acting
conditions, including dramatic pauses, quiet
speech, paraphrasing, and skipped dialogue.

### Data collection
- 115 original audio recordings
- 20 unique dialogue lines
- 11.33 minutes of recorded audio
- Six performance categories
- One human performer
- 16 kHz mono audio

### Initial dataset statistics
- 76 positive examples
- 39 negative examples
- Zero missing transcriptions
- Zero duplicate recording IDs
- Mean transcription latency: 0.409 seconds

### Engineering iterations
Initially used automatic voice activity detection,
but premature endpoint detection caused recordings
to terminate before the performer could finish.

Manual start/stop recording was introduced, but
intermittent recording hangs motivated a switch
to fixed-duration recording.

### Limitations
Recordings come from a single performer and
include directed rather than spontaneous acting
conditions. Recording duration includes silence.
Labels are based on the performer's intended
turn completion, not transcription accuracy.

## Experiment: Synthetic-to-Real Generalization

The selected MLP contains 305 trainable parameters
and was trained exclusively on synthetic dialogue.

### Synthetic test set (297 examples)
- Rule-based accuracy: 91.58%
- Logistic regression accuracy: 100%
- MLP accuracy: 100%

### Real validation set (22 recordings)
- Rule-based accuracy: 81.82%
- Logistic regression accuracy: 90.91%
- MLP accuracy: 95.45%
- MLP precision: 100%
- MLP recall: 92.86%
- MLP F1: 96.30%

The MLP improved accuracy by 13.63 percentage
points over the rule-based baseline.

### Error analysis
The only MLP error occurred during quiet speech.
The expected dialogue was "Look at me," while
Whisper transcribed "Okay me."

This illustrates the dependency of text-based cue
detection on upstream speech recognition quality.

### Computational efficiency
Median classifier latency:
- Rule-based: 0.1480 ms
- Logistic regression: 0.1536 ms
- MLP: 0.1156 ms

Latency excludes speech recognition and feature
extraction.

### Limitations
The real validation dataset contains only 22
recordings across four unique dialogue lines
from one performer. Results are preliminary.

The real test partition remains reserved.

### Deployment decision

The A2 model, trained on synthetic and real
acting data, was selected for deployment.

Although A2 and the original MLP achieved the
same validation accuracy of 95.45%, A2 achieved
100% recall and a higher F1 score of 96.55%.

As an actor and intended user of the application,
I would rather occasionally be interrupted than
have to repeat a line because the scene partner
failed to recognize my cue. Repeating dialogue
can disrupt the emotional continuity of a scene.

Therefore, minimizing missed cues was prioritized
over completely eliminating premature responses.

This decision was made using validation results
before evaluating the held-out real test set.

## Experiment: First Live ML Rehearsal

### Configuration
- A2 trained neural network
- Response threshold: 0.5
- Whisper tiny.en
- Silero VAD
- Kokoro British Male Lewis

### Results
- Recognized cues: 6/6
- Total cue evaluations: 11
- Scene duration: 73.03 seconds
- Average cue processing: 4.852 ms
- Maximum cue processing: 30.856 ms
- Audio preparation: 18.54 seconds

### Qualitative user feedback

Response time was excellent and the interaction
became increasingly natural toward the end of
the scene.

The first dialogue line required repetition
because of speech recognition errors.

The classifier successfully handled dialogue
broken into multiple speech segments.

However, the synthesized voice sounded highly
robotic and lacked believable emotional delivery.

### Next iteration

Investigate a larger speech recognition model
and more expressive speech synthesis.

Preserve pre-generated dialogue caching to
maintain fast live response times.

## Experiment: Speech Recognition Model Upgrade

Compared Whisper tiny.en and base.en during
two live rehearsals of the same scene.

| Metric | Tiny | Base |
|---|---|---|
| Recognized cues | 6/6 | 6/6 |
| Cue evaluations | 11 | 10 |
| Mean transcription latency | 0.295s | 0.565s |
| Scene duration | 73.03s | 63.48s |

The previously problematic first line was
recognized immediately using base.en.

Some transcription errors remained, but the
trained cue classifier successfully handled
several incorrect or incomplete transcriptions.

Cached speech preparation required only 0.01s.

Decision: Retain base.en for the next iteration,
accepting additional transcription latency
in exchange for potentially better recognition.

Limitations: These were separate live
performances, not identical audio recordings.
The comparison does not establish a controlled
difference in transcription accuracy.

## Experiment: Expressive Speech Generation

### Motivation

Although the initial Kokoro implementation produced
intelligible dialogue, the generated performances
did not consistently contain believable emotional
choices for acting practice.

### Approaches investigated

- Independent Qwen VoiceDesign generation
- Reference-conditioned Qwen generation
- Different voice descriptions and acting directions
- Sampling temperature adjustments
- Continuous generation followed by dialogue segmentation

### Observations

Independent VoiceDesign generation produced expressive
dialogue, but the perceived age, accent, and vocal
identity could vary between lines.

Reference-conditioned generation was investigated to
improve consistency, but its perceived expressiveness
was not always satisfactory.

Continuous generation was explored to preserve voice
identity across a scene. However, full-scene testing
revealed speech quality and segmentation problems.

### Final decision

Independent expressive generation was retained as
a user-facing option, alongside reference-conditioned
and lightweight alternatives.

Continuous generation was removed from the interface.

Individual regenerated dialogue recordings produced
acceptable improvements, although speaker identity
was not perfectly consistent.

Audio caching was retained to minimize speech generation
during live scene interaction.

### Limitations

Voice quality was primarily assessed qualitatively
by the project author. These observations do not
constitute a controlled multi-listener evaluation.


## Experiment: Final Held-Out Evaluation

The A2 model was selected using validation performance
before examining the held-out real test partition.

A2 validation performance:

- Accuracy: 95.45%
- Precision: 93.33%
- Recall: 100%
- F1: 96.55%

A2 held-out test performance:

- Accuracy: 77.27%
- Precision: 100%
- Recall: 64.29%
- F1: 78.26%
- True positives: 9
- True negatives: 8
- False positives: 0
- False negatives: 5

The held-out results indicate that validation performance
overestimated generalization to new dialogue lines.

B1 achieved 90.91% held-out accuracy, but because these
results were observed during final testing, this should
not be interpreted as an independent validation-based
selection of B1.

Paraphrased dialogue and speech recognition errors
were important sources of failure.

Further evaluation should include additional speakers,
more unique dialogue lines, and independently recorded
acting performances.

Complete results are available in:

- docs/results/final_test_results.csv
- docs/results/final_test_predictions.csv
- docs/results/final_selected_model_errors.csv
- docs/results/final_model_comparison.png
- docs/results/final_selected_category_accuracy.png
