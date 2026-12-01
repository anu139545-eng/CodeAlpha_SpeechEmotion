from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import librosa
import librosa.display

# Load metadata
df = pd.read_csv("data/processed/audio_metadata.csv")

# Create output folder
Path("outputs").mkdir(exist_ok=True)

sns.set_theme(style="whitegrid")

# 1. Emotion Distribution
plt.figure(figsize=(10, 6))
sns.countplot(
    data=df,
    x="emotion_name",
    order=df["emotion_name"].value_counts().index
)
plt.title("RAVDESS Emotion Distribution")
plt.xlabel("Emotion")
plt.ylabel("Number of Audio Samples")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig("outputs/emotion_distribution.png", dpi=300)
plt.close()

# 2. Actor Distribution
plt.figure(figsize=(12, 6))
sns.countplot(data=df, x="actor")
plt.title("Audio Samples Per Actor")
plt.xlabel("Actor ID")
plt.ylabel("Number of Samples")
plt.tight_layout()
plt.savefig("outputs/actor_distribution.png", dpi=300)
plt.close()

# 3. Audio Waveform and Mel Spectrogram
sample_file = next(
    Path("data/raw/RAVDESS").rglob("*.wav")
)

audio, sr = librosa.load(sample_file, sr=None)

fig, axes = plt.subplots(2, 1, figsize=(12, 8))

librosa.display.waveshow(audio, sr=sr, ax=axes[0])
axes[0].set_title("Speech Audio Waveform")

mel = librosa.feature.melspectrogram(
    y=audio,
    sr=sr,
    n_mels=128
)

mel_db = librosa.power_to_db(mel, ref=mel.max())

librosa.display.specshow(
    mel_db,
    sr=sr,
    x_axis="time",
    y_axis="mel",
    ax=axes[1]
)
axes[1].set_title("Mel Spectrogram")

plt.tight_layout()
plt.savefig("outputs/audio_analysis.png", dpi=300)
plt.close()

print("All visualizations generated successfully!")
print("Check the outputs folder.")