from pathlib import Path
import pandas as pd

# Dataset path
DATASET_PATH = Path("data/raw/RAVDESS")

# Collect audio files
audio_files = list(DATASET_PATH.rglob("*.wav"))

# Extract dataset information
records = []

for file in audio_files:
    parts = file.stem.split("-")

    records.append({
        "filename": file.name,
        "modality": parts[0],
        "vocal_channel": parts[1],
        "emotion": parts[2],
        "intensity": parts[3],
        "statement": parts[4],
        "repetition": parts[5],
        "actor": parts[6]
    })

# Create DataFrame
df = pd.DataFrame(records)

# Emotion labels
emotion_labels = {
    "01": "Neutral",
    "02": "Calm",
    "03": "Happy",
    "04": "Sad",
    "05": "Angry",
    "06": "Fearful",
    "07": "Disgust",
    "08": "Surprised"
}

df["emotion_name"] = df["emotion"].map(emotion_labels)

# Display report
print("\n========== EMOTIONSENSE AI ==========")
print("Total Audio Files:", len(df))
print("Total Actors:", df["actor"].nunique())

print("\nEmotion Distribution:")
print(df["emotion_name"].value_counts())

print("\nActor Distribution:")
print(df["actor"].value_counts().sort_index())

# Save metadata
Path("data/processed").mkdir(parents=True, exist_ok=True)
df.to_csv("data/processed/audio_metadata.csv", index=False)

print("\nMetadata saved successfully!")