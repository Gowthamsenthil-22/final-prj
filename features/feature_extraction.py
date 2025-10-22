import librosa
import numpy as np

def extract_features(file_path, n_mfcc=40):
    try:
        # Load audio
        y, sr = librosa.load(file_path, sr=None, mono=True)

        # --- Mel Spectrogram ---
        mel_spec = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, fmax=8000)
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)

        # --- MFCC ---
        mfccs = librosa.feature.mfcc(S=mel_spec_db, n_mfcc=n_mfcc)
        mfccs_mean = np.mean(mfccs.T, axis=0)

        # --- Chroma ---
        chroma = librosa.feature.chroma_stft(y=y, sr=sr)
        chroma_mean = np.mean(chroma.T, axis=0)

        # --- Spectral Contrast ---
        spec_contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
        spec_contrast_mean = np.mean(spec_contrast.T, axis=0)

        # --- Tonnetz ---
        tonnetz = librosa.feature.tonnetz(y=librosa.effects.harmonic(y), sr=sr)
        tonnetz_mean = np.mean(tonnetz.T, axis=0)

        # Combine all features
        features = np.hstack([
            mfccs_mean,
            chroma_mean,
            spec_contrast_mean,
            tonnetz_mean
        ])

        return features

    except Exception as e:
        print(f"Feature extraction error: {e}")
        return None
