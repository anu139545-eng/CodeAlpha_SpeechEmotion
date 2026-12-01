from pathlib import Path
import numpy as np
import pandas as pd
import librosa
from tqdm import tqdm

DATASET_PATH = Path("data/raw/RAVDESS")
OUTPUT_PATH = Path("data/processed")

OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

# Extract MFCC and complementary audio features
def extract_features(file_path):
    audio, sr = librosa.load(file_path, sr=22050)

    # MFCC features
    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sr,
        n_mfcc=40
    )

    # Mel spectrogram
    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=sr,
        n_mels=128
    )

    # Spectral features
    centroid = librosa.feature.spectral_centroid(
        y=audio, sr=sr
    )

    zcr = librosa.feature.zero_crossing_rate(audio)

    # Combine statistical summaries
    features = np.concatenate([
        np.mean(mfcc, axis=1),
        np.std(mfcc, axis=1),
        np.mean(mel, axis=1),
        np.mean(centroid, axis=1),
        np.mean(zcr, axis=1)
    ])

    return features


# Load metadata
metadata = pd.read_csv(
    OUTPUT_PATH / "audio_metadata.csv"
)

feature_records = []

for _, row in tqdm(
    metadata.iterrows(),
    total=len(metadata),
    desc="Extracting audio features"
):
    file_path = next(
        DATASET_PATH.rglob(row["filename"])
    )

    features = extract_features(file_path)

    record = {
        "filename": row["filename"],
        "emotion": row["emotion"],
        "emotion_name": row["emotion_name"],
        "actor": row["actor"]
    }

    for i, value in enumerate(features):
        record[f"feature_{i}"] = value

    feature_records.append(record)


# Save extracted features
feature_df = pd.DataFrame(feature_records)

feature_df.to_csv(
    OUTPUT_PATH / "extracted_features.csv",
    index=False
)

print("\nMFCC feature extraction completed!")
print("Total samples:", len(feature_df))
print("Total features:", len(feature_df.columns) - 4)
print("Saved: data/processed/extracted_features.csv")