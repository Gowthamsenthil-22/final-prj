# Human Emotion Detection from Voice (Privacy-friendly)

## Overview
This Streamlit app detects human emotion from voice audio (WAV).
Features:
- Upload WAV file or record directly in the app (requires `streamlit-audio-recorder`).
- Privacy-friendly: audio is not permanently stored on disk; processed in-memory/temp files are deleted.
- Includes `train_model.py` to train a RandomForest model using the RAVDESS dataset (you must download RAVDESS and place WAVs under `data/RAVDESS/`).

## Quick start (run immediately)
1. Create and activate a virtualenv (recommended).
2. Install requirements: `pip install -r requirements.txt`
3. Run the app: `streamlit run app.py`
4. If you don't have a trained model, the included dummy model will allow testing (predicts 'neutral').

## Training with RAVDESS
1. Download the RAVDESS dataset and place WAV files in `data/RAVDESS/`.
2. Run: `python train_model.py`
3. This will create `models/emotion_model_trained.pkl` (trained model & label encoder).

## Privacy
- The app avoids saving user audio permanently. Temporary files may be created during processing and are removed after prediction.

## Notes
- The recorder depends on a third-party Streamlit component; if it does not work, use file upload.
- The feature extraction uses librosa and may take time for large files.
