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