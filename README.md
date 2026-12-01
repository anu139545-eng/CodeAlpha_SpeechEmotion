
# EmotionSense AI
### Advanced Speech Emotion Recognition & Analysis Platform

## Project Overview
EmotionSense AI is a machine learning-based speech emotion recognition system that analyzes audio recordings and predicts the emotion expressed in speech.

## Technologies Used
- Python
- Scikit-learn
- Librosa
- NumPy
- Pandas
- Streamlit
- Matplotlib
- Seaborn

## Dataset
RAVDESS Speech Audio Dataset.

## Supported Emotions
1. Neutral
2. Calm
3. Happy
4. Sad
5. Angry
6. Fearful
7. Disgust
8. Surprised

## Machine Learning Models
- Tuned Support Vector Machine (SVM)
- Random Forest
- Extra Trees

## Model Performance
**Best Model:** Tuned SVM

- Accuracy: 46.67%
- Macro F1 Score: 45.39%

## Demo Video

[Watch EmotionSense AI Demo](demo/EmotionSense_Demo.mp4)

## Features
- Audio upload and emotion prediction
- Model performance comparison
- Confusion matrix visualization
- Emotion-wise performance analysis
- Interactive Streamlit dashboard

## How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
python -m streamlit run app.py
```

## Disclaimer
This project is developed for educational purposes. Predicted emotions are machine learning estimates and should not be treated as definitive assessments of a person's feelings.
