
import numpy as np
import pandas as pd
import soundfile as sf

from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent


ACOUSTIC_FEATURE_NAMES = [

    "mean_rms",
    "std_rms",
    "peak_rms",
    "active_duration",
    "internal_silence_ratio",
    "zero_crossing_rate",
    "spectral_centroid",
    "spectral_centroid_std"

]


def extract_acoustic_features(
    audio,
    sample_rate=16000
):

    audio = np.asarray(
        audio,
        dtype=np.float32
    ).flatten()

    frame_size = int(0.025 * sample_rate)

    hop_size = int(0.010 * sample_rate)

    if len(audio) < frame_size:

        return np.zeros(
            len(ACOUSTIC_FEATURE_NAMES),
            dtype=np.float32
        )

    frames = np.array([

        audio[start:start + frame_size]

        for start in range(
            0,
            len(audio) - frame_size + 1,
            hop_size
        )

    ])

    # Short-term signal energy.

    rms = np.sqrt(
        np.mean(frames ** 2, axis=1)
    )

    peak_rms = np.max(rms)

    if peak_rms < 1e-6:

        return np.zeros(
            len(ACOUSTIC_FEATURE_NAMES),
            dtype=np.float32
        )

    # Identify potentially active speech frames.

    threshold = max(
        peak_rms * 0.10,
        0.0001
    )

    active = rms >= threshold

    active_indices = np.where(active)[0]

    if len(active_indices) == 0:

        return np.zeros(
            len(ACOUSTIC_FEATURE_NAMES),
            dtype=np.float32
        )

    first = active_indices[0]

    last = active_indices[-1]

    active_frames = frames[active]

    active_rms = rms[active]

    # Exclude leading and trailing silence.

    internal_active = active[first:last + 1]

    internal_silence_ratio = (
        1.0 - np.mean(internal_active)
    )

    active_duration = (
        len(active_indices) * hop_size
        / sample_rate
    )

    # Zero-crossing rate.

    zero_crossings = np.mean(

        (
            active_frames[:, 1:] >= 0
        ) != (
            active_frames[:, :-1] >= 0
        ),

        axis=1

    )

    # Frequency-domain features.

    window = np.hanning(frame_size)

    spectrum = np.abs(

        np.fft.rfft(
            active_frames * window,
            axis=1
        )

    )

    frequencies = np.fft.rfftfreq(
        frame_size,
        d=1.0 / sample_rate
    )

    centroid = (

        np.sum(
            spectrum * frequencies,
            axis=1
        )

        /

        (
            np.sum(spectrum, axis=1)
            + 1e-10
        )

    )

    features = np.array([

        np.mean(active_rms),

        np.std(active_rms),

        peak_rms,

        active_duration,

        internal_silence_ratio,

        np.mean(zero_crossings),

        np.mean(centroid),

        np.std(centroid)

    ], dtype=np.float32)

    return features


def main():

    df = pd.read_csv(
        ROOT / "data/training/realcues_split.csv"
    )

    # Extract development features only.
    # Reserve test recordings for final evaluation.

    df = df[
        df["split"] != "test"
    ].copy()

    all_features = []

    for _, row in df.iterrows():

        audio_path = ROOT / row["audio_file"]

        audio, sample_rate = sf.read(
            audio_path,
            dtype="float32"
        )

        if audio.ndim > 1:

            audio = audio.mean(axis=1)

        features = extract_acoustic_features(
            audio,
            sample_rate
        )

        all_features.append(features)

    acoustic_df = pd.DataFrame(

        all_features,

        columns=ACOUSTIC_FEATURE_NAMES,

        index=df.index

    )

    combined = pd.concat(
        [df, acoustic_df],
        axis=1
    )

    output = (
        ROOT /
        "data/training/realcues_acoustic.csv"
    )

    combined.to_csv(
        output,
        index=False
    )

    print("\nACOUSTIC FEATURE EXTRACTION COMPLETE")

    print(f"Development recordings: {len(combined)}")

    print(
        f"New acoustic features: "
        f"{len(ACOUSTIC_FEATURE_NAMES)}"
    )

    print("\nFeature statistics:")

    print(

        combined[
            ACOUSTIC_FEATURE_NAMES
        ].describe().round(4).to_string()

    )

    print("\nAverage features by category:")

    print(

        combined.groupby("category")[
            ACOUSTIC_FEATURE_NAMES
        ].mean().round(4).to_string()

    )

    print("\nMissing acoustic values:")

    print(
        acoustic_df.isna().sum().sum()
    )

    print(f"\nSaved to: {output}")


if __name__ == "__main__":

    main()
