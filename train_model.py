import os
import librosa
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, accuracy_score
from imblearn.over_sampling import SMOTE
from tqdm import tqdm

# ---------- Extract Features ----------
def extract_features(file_name):
    try:
        y, sr = librosa.load(file_name, res_type='kaiser_fast')
        mfccs = np.mean(librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40).T, axis=0)
        chroma = np.mean(librosa.feature.chroma_stft(y=y, sr=sr).T, axis=0)
        mel = np.mean(librosa.feature.melspectrogram(y=y, sr=sr).T, axis=0)
        contrast = np.mean(librosa.feature.spectral_contrast(y=y, sr=sr).T, axis=0)
        tonnetz = np.mean(librosa.feature.tonnetz(y=librosa.effects.harmonic(y), sr=sr).T, axis=0)
        return np.hstack([mfccs, chroma, mel, contrast, tonnetz])
    except Exception as e:
        print(f"⚠️ Skipping file {file_name} due to error: {e}")
        return None

# ---------- Emotion Mapping ----------
emotion_map = {
    '01': 'neutral', '02': 'calm', '03': 'happy', '04': 'sad',
    '05': 'angry', '06': 'fearful', '07': 'disgust', '08': 'surprised'
}

# ---------- Load Dataset ----------
features, labels = [], []

# Auto-detect folder
DATASET_DIR = "Audio_Speech_Actors_01-24"
if not os.path.exists(DATASET_DIR):
    print(f"❌ Dataset folder '{DATASET_DIR}' not found! Place it in the project root.")
    exit()

print("🔍 Scanning dataset for audio files...")
all_files = []
for root, _, files in os.walk(DATASET_DIR):
    for file in files:
        if file.endswith(".wav"):
            all_files.append(os.path.join(root, file))

if len(all_files) == 0:
    print("❌ No .wav files found! Check dataset path or extraction.")
    exit()

print(f"✅ Found {len(all_files)} audio files. Extracting features...\n")

for file_path in tqdm(all_files, desc="Extracting features"):
    file_name = os.path.basename(file_path)
    emotion_code = file_name.split("-")[2]
    emotion = emotion_map.get(emotion_code)
    if emotion:
        f = extract_features(file_path)
        if f is not None:
            features.append(f)
            labels.append(emotion)

if len(features) == 0:
    print("❌ No features extracted. Exiting.")
    exit()

X = np.array(features)
y = np.array(labels)

# ---------- Normalize & Balance ----------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

le = LabelEncoder()
y_encoded = le.fit_transform(y)

# Balance dataset using SMOTE
print("\n⚖️ Balancing dataset with SMOTE...")
smote = SMOTE(random_state=42)
X_res, y_res = smote.fit_resample(X_scaled, y_encoded)

# ---------- Split ----------
X_train, X_test, y_train, y_test = train_test_split(
    X_res, y_res, test_size=0.2, random_state=42, stratify=y_res
)

# ---------- Train ----------
print("\n🚀 Training Random Forest model...")
model = RandomForestClassifier(n_estimators=400, max_depth=20, random_state=42)
model.fit(X_train, y_train)

# ---------- Evaluate ----------
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred) * 100
print(f"\n✅ Accuracy: {acc:.2f}%")
print("\n📊 Classification Report:")
print(classification_report(y_test, y_pred, target_names=le.classes_))

# ---------- Save ----------
os.makedirs("models", exist_ok=True)
joblib.dump({'model': model, 'scaler': scaler, 'le': le}, 'models/emotion_model.pkl')
print("\n💾 Model saved successfully at 'models/emotion_model.pkl' 🎉")
