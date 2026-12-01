
from pathlib import Path

import joblib
import librosa
import numpy as np
import pandas as pd


MODEL_PATH = Path("models/best_emotion_model.joblib")
ENCODER_PATH = Path("models/label_encoder.joblib")


def extract_audio_features(audio_path):
    """Extract the same 210 features used during model training."""

    audio, sr = librosa.load(audio_path, sr=22050)

    if len(audio) == 0:
        raise ValueError("The uploaded audio file is empty.")

    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sr,
        n_mfcc=40
    )

    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=sr,
        n_mels=128
    )

    centroid = librosa.feature.spectral_centroid(
        y=audio,
        sr=sr
    )

    zcr = librosa.feature.zero_crossing_rate(audio)

    features = np.concatenate([
        np.mean(mfcc, axis=1),
        np.std(mfcc, axis=1),
        np.mean(mel, axis=1),
        np.mean(centroid, axis=1),
        np.mean(zcr, axis=1)
    ])

    return features.reshape(1, -1)


def predict_emotion(audio_path):

    if not MODEL_PATH.exists() or not ENCODER_PATH.exists():
        raise FileNotFoundError(
            "Trained model or label encoder not found. "
            "Run src/train_models.py first."
        )

    model = joblib.load(MODEL_PATH)
    encoder = joblib.load(ENCODER_PATH)

    features = extract_audio_features(audio_path)

    feature_df = pd.DataFrame(
        features,
        columns=[
            f"feature_{i}"
            for i in range(features.shape[1])
        ]
    )

    prediction = model.predict(feature_df)[0]

    emotion = encoder.inverse_transform([prediction])[0]

    confidence = None

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(feature_df)[0]
        confidence = float(np.max(probabilities))

    return {
        "emotion": emotion,
        "confidence": confidence
    }
