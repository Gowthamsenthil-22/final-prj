import streamlit as st
import numpy as np
import librosa
import soundfile as sf
import io, os, tempfile, joblib
from audio_recorder_streamlit import audio_recorder

# ---------- Page Setup ----------
st.set_page_config(page_title='🎤 Human Emotion Detection', layout='centered')
st.markdown("""
<h1 style='text-align:center;'>🎧 Human Emotion Detection from Voice</h1>
<p style='text-align:center;'>Upload or record your voice to detect emotion using Machine Learning.</p>
<hr>
""", unsafe_allow_html=True)

# ---------- Load Model ----------
MODEL_PATH = "models/emotion_model.pkl"
if not os.path.exists(MODEL_PATH):
    st.error("⚠️ Model not found. Please train first using train_model.py")
    st.stop()

saved = joblib.load(MODEL_PATH)
model = saved["model"]
scaler = saved["scaler"]
le = saved["le"]

# ---------- Feature Extraction ----------
def extract_features(file_name):
    try:
        audio, sample_rate = librosa.load(file_name, res_type='kaiser_fast')
        mfccs = np.mean(librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=40).T, axis=0)
        chroma = np.mean(librosa.feature.chroma_stft(y=audio, sr=sample_rate).T, axis=0)
        mel = np.mean(librosa.feature.melspectrogram(y=audio, sr=sample_rate).T, axis=0)
        contrast = np.mean(librosa.feature.spectral_contrast(y=audio, sr=sample_rate).T, axis=0)
        tonnetz = np.mean(librosa.feature.tonnetz(y=librosa.effects.harmonic(audio), sr=sample_rate).T, axis=0)
        features = np.hstack([mfccs, chroma, mel, contrast, tonnetz])
        return features
    except Exception as e:
        st.error(f"❌ Error extracting features: {e}")
        return None


# ---------- Audio Handling ----------
def read_audio(file_like):
    if hasattr(file_like, 'seek'):
        file_like.seek(0)
    y, sr = librosa.load(file_like, sr=None, mono=True)
    return y, sr


# ---------- Prediction ----------
def predict_emotion(file_like):
    try:
        y, sr = read_audio(file_like)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            sf.write(tmp.name, y, sr)
            tmp_path = tmp.name

        features = extract_features(tmp_path)
        os.unlink(tmp_path)

        if features is None:
            return "❌ Could not extract features."

        X = np.array([features])
        X_scaled = scaler.transform(X)

        pred = model.predict(X_scaled)[0]
        label = le.inverse_transform([pred])[0]
        return label

    except Exception as e:
        return f"❌ Error processing audio: {e}"


# ---------- UI Layout ----------
col1, col2 = st.columns(2)

with col1:
    st.subheader("📁 Upload Audio File")
    uploaded = st.file_uploader("Choose a file (WAV or MP3)", type=["wav", "mp3"])

with col2:
    st.subheader("🎙️ Record Voice")
    recorded = audio_recorder(pause_threshold=2.0, sample_rate=16000)
    if recorded:
        st.audio(recorded, format="audio/wav")
        recorded = io.BytesIO(recorded)

# ---------- Analyze Button ----------
input_audio = uploaded or recorded

if st.button("🔍 Analyze Emotion"):
    if not input_audio:
        st.warning("Please upload or record audio first.")
    else:
        st.info("Analyzing emotion... Please wait ⏳")
        result = predict_emotion(input_audio)
        if "❌" in result or "Error" in result:
            st.error(result)
        else:
            st.success(f"Predicted Emotion: **{result.upper()}**")

# ---------- Footer ----------
st.markdown("""
<hr>
<p style='text-align:center; color:gray;'>Developed with ❤️ using Streamlit & Librosa</p>
""", unsafe_allow_html=True)
