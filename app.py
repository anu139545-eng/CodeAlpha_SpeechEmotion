import streamlit as st
import pandas as pd
from pathlib import Path
import tempfile
import os

from src.predict_emotion import predict_emotion


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="EmotionSense AI",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #0e1117;
}

h1 {
    color: #8ba8ff;
    font-weight: 800;
}

h2, h3 {
    color: #dce5ff;
}

.subtitle {
    color: #aab4cc;
    font-size: 18px;
}

div[data-testid="stMetric"] {
    background-color: #1b2233;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #303b55;
}

section[data-testid="stSidebar"] {
    background-color: #151b29;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# PROJECT PATHS
# ==========================================

OUTPUT_DIR = Path("outputs")

MODEL_RESULTS = OUTPUT_DIR / "model_comparison.csv"
CONFUSION_MATRIX = OUTPUT_DIR / "confusion_matrix.csv"


# ==========================================
# HEADER
# ==========================================

st.title("🎙️ EmotionSense AI")

st.markdown(
    '<p class="subtitle">'
    'Advanced Speech Emotion Recognition & Analysis Platform'
    '</p>',
    unsafe_allow_html=True
)

st.divider()


# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.title("🎛️ Navigation")

page = st.sidebar.radio(
    "Select Module",
    [
        "Home",
        "Emotion Prediction",
        "Model Performance",
        "About Project"
    ]
)

st.sidebar.divider()

st.sidebar.info(
    "AI-powered speech analysis using acoustic "
    "features and machine learning."
)


# ==========================================
# HOME PAGE
# ==========================================

if page == "Home":

    st.header("Welcome to EmotionSense AI")

    st.write(
        "Explore speech emotion recognition through "
        "machine learning and acoustic feature analysis."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Audio Samples", "1,440")
    col2.metric("Emotion Classes", "8")
    col3.metric("Actors", "24")

    st.divider()

    st.subheader("Supported Emotion Categories")

    emotions = [
        "😐 Neutral",
        "😌 Calm",
        "😊 Happy",
        "😢 Sad",
        "😠 Angry",
        "😨 Fearful",
        "🤢 Disgust",
        "😲 Surprised"
    ]

    cols = st.columns(4)

    for index, emotion in enumerate(emotions):
        with cols[index % 4]:
            st.markdown(f"### {emotion}")

    st.divider()

    st.subheader("Dataset Emotion Distribution")

    distribution_path = OUTPUT_DIR / "emotion_distribution.png"

    if distribution_path.exists():
        st.image(
            str(distribution_path),
            use_container_width=True
        )
    else:
        st.warning("Emotion distribution chart not found.")


# ==========================================
# EMOTION PREDICTION PAGE
# ==========================================

elif page == "Emotion Prediction":

    st.header("🎧 Speech Emotion Analyzer")

    st.write(
        "Upload a WAV audio recording to generate "
        "a machine learning prediction."
    )

    uploaded_file = st.file_uploader(
        "Upload Speech Audio",
        type=["wav"]
    )

    if uploaded_file is not None:

        st.audio(
            uploaded_file,
            format="audio/wav"
        )

        if st.button("Analyze Audio", type="primary"):

            temp_path = None

            try:
                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".wav"
                ) as temp_file:

                    temp_file.write(uploaded_file.getvalue())
                    temp_path = temp_file.name

                with st.spinner("Analyzing audio features..."):

                    result = predict_emotion(temp_path)

                emotion = result["emotion"]
                confidence = result["confidence"]

                st.success("Audio analysis completed!")

                st.divider()

                st.subheader("Prediction Result")

                st.markdown(
                    f"# 🎯 {emotion}"
                )

                if confidence is not None:

                    st.metric(
                        "Estimated Model Probability",
                        f"{confidence * 100:.2f}%"
                    )

                    st.caption(
                        "This is the model's predicted probability, "
                        "not a verified measure of emotional certainty."
                    )

                else:
                    st.info(
                        "Probability information is unavailable."
                    )

                st.warning(
                    "This result is an AI prediction based on audio "
                    "features. It does not determine a person's "
                    "actual feelings or mental state."
                )

                if "history" not in st.session_state:
                    st.session_state.history = []

                st.session_state.history.append({
                    "Audio File": uploaded_file.name,
                    "Predicted Emotion": emotion,
                    "Estimated Probability": (
                        f"{confidence * 100:.2f}%"
                        if confidence is not None
                        else "Unavailable"
                    )
                })

            except Exception as error:

                st.error(f"Analysis failed: {error}")

            finally:

                if temp_path and os.path.exists(temp_path):
                    os.remove(temp_path)

    if (
        "history" in st.session_state
        and st.session_state.history
    ):

        st.divider()

        st.subheader("Recent Prediction History")

        history_df = pd.DataFrame(
            st.session_state.history
        )

        st.dataframe(
            history_df.iloc[::-1],
            use_container_width=True,
            hide_index=True
        )


# ==========================================
# MODEL PERFORMANCE PAGE
# ==========================================

elif page == "Model Performance":

    st.header("📊 Model Performance Analysis")

    if MODEL_RESULTS.exists():

        results_df = pd.read_csv(MODEL_RESULTS)

        st.subheader("Model Comparison")

        # Find best model using Macro F1
        best_index = results_df["Macro_F1"].idxmax()
        best_model = results_df.loc[best_index]

        st.success(
            f"Best Performing Model: {best_model['Model']}"
        )

        # Performance metrics
        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Best Model Accuracy",
            f"{best_model['Accuracy'] * 100:.2f}%"
        )

        col2.metric(
            "Best Model Macro F1",
            f"{best_model['Macro_F1'] * 100:.2f}%"
        )

        col3.metric(
            "Models Evaluated",
            str(len(results_df))
        )

        st.divider()

        st.subheader("Detailed Performance Table")

        display_df = results_df.copy()

        percentage_columns = [
            "Accuracy",
            "Precision",
            "Recall",
            "Macro_F1"
        ]

        for column in percentage_columns:
            display_df[column] = (
                display_df[column] * 100
            ).round(2)

        display_df = display_df.rename(columns={
            "Accuracy": "Accuracy (%)",
            "Precision": "Precision (%)",
            "Recall": "Recall (%)",
            "Macro_F1": "Macro F1 (%)"
        })

        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "The best model is selected using Macro F1 score."
        )

    else:

        st.warning(
            "Model comparison results are unavailable."
        )

    st.divider()

    st.subheader("Performance Visualizations")

    chart_files = [
        ("Accuracy Comparison", "accuracy_comparison.png"),
        ("Performance Metrics", "performance_metrics.png"),
        ("Confusion Matrix", "confusion_matrix_heatmap.png"),
        ("Emotion-wise Performance", "emotion_wise_performance.png")
    ]

    for index in range(0, len(chart_files), 2):

        col1, col2 = st.columns(2)

        for column, chart in zip(
            [col1, col2],
            chart_files[index:index + 2]
        ):

            title, filename = chart
            chart_path = OUTPUT_DIR / filename

            with column:

                st.markdown(f"### {title}")

                if chart_path.exists():
                    st.image(
                        str(chart_path),
                        use_container_width=True
                    )
                else:
                    st.warning(
                        f"{filename} not found."
                    )

    if CONFUSION_MATRIX.exists():

        st.divider()

        st.subheader("Confusion Matrix Data")

        confusion_df = pd.read_csv(
            CONFUSION_MATRIX,
            index_col=0
        )

        st.dataframe(
            confusion_df,
            use_container_width=True
        )

    st.info(
        "Evaluation note: Results are based on an "
        "actor-independent test split. Performance may vary "
        "for new speakers and recording conditions."
    )


# ==========================================
# ABOUT PROJECT PAGE
# ==========================================

elif page == "About Project":

    st.header("About EmotionSense AI")

    st.write("""
    EmotionSense AI is a machine-learning-based speech
    emotion recognition platform.

    It extracts acoustic features from speech audio and
    uses trained machine learning models to predict
    emotion categories.
    """)

    st.subheader("Technical Features")

    st.markdown("""
    - MFCC feature extraction
    - Mel spectrogram analysis
    - Spectral centroid analysis
    - Zero-crossing rate
    - Machine learning classification
    - Model performance evaluation
    - Audio-based emotion prediction
    """)

    st.subheader("Technology Stack")

    st.markdown("""
    - Python
    - Streamlit
    - Librosa
    - NumPy and Pandas
    - Scikit-learn
    - Matplotlib
    - Seaborn
    """)

    st.subheader("Dataset Information")

    st.write("""
    Dataset: RAVDESS Speech Audio

    Total recordings: 1,440

    Number of actors: 24

    Emotion categories: 8
    """)

    st.warning("""
    Important Disclaimer:

    Speech emotion predictions are uncertain model estimates.
    They do not establish a person's actual feelings,
    mental state, or personality.

    This project is intended for educational and research use.
    """)


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "EmotionSense AI | Speech Emotion Recognition "
    "| Educational & Research Prototype"
)