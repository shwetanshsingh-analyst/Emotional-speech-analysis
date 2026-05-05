"""
Feature Extraction Module for Speech Emotion Recognition
Extracts MFCC, Chroma, Mel Spectrogram, ZCR, RMSE features from audio files
"""

import numpy as np
import librosa
import librosa.display
import soundfile as sf
import os
import warnings
warnings.filterwarnings('ignore')


# RAVDESS emotion mapping
EMOTION_MAP = {
    '01': 'neutral',
    '02': 'calm',
    '03': 'happy',
    '04': 'sad',
    '05': 'angry',
    '06': 'fearful',
    '07': 'disgust',
    '08': 'surprised'
}

EMOTION_COLORS = {
    'neutral':   '#94A3B8',
    'calm':      '#38BDF8',
    'happy':     '#FACC15',
    'sad':       '#818CF8',
    'angry':     '#F87171',
    'fearful':   '#A78BFA',
    'disgust':   '#34D399',
    'surprised': '#FB923C'
}

EMOTIONS = list(EMOTION_MAP.values())
NUM_CLASSES = len(EMOTIONS)


def extract_features(file_path: str, mfcc: bool = True, chroma: bool = True,
                     mel: bool = True, zcr: bool = True, rms: bool = True,
                     n_mfcc: int = 40) -> np.ndarray:
    """
    Extract audio features from a single audio file.
    
    Args:
        file_path: Path to audio file (.wav)
        mfcc: Include MFCC features
        chroma: Include Chroma features
        mel: Include Mel spectrogram features
        zcr: Include Zero Crossing Rate
        rms: Include Root Mean Square Energy
        n_mfcc: Number of MFCC coefficients
    
    Returns:
        1D numpy array of concatenated features
    """
    features = []
    
    try:
        # Load audio
        X, sample_rate = librosa.load(file_path, res_type='kaiser_fast', duration=3.0)
        
        if mfcc:
            mfccs = librosa.feature.mfcc(y=X, sr=sample_rate, n_mfcc=n_mfcc)
            mfccs_delta = librosa.feature.delta(mfccs)
            mfccs_delta2 = librosa.feature.delta(mfccs, order=2)
            features.append(np.mean(mfccs.T, axis=0))
            features.append(np.std(mfccs.T, axis=0))
            features.append(np.mean(mfccs_delta.T, axis=0))
            features.append(np.mean(mfccs_delta2.T, axis=0))
        
        if chroma:
            stft = np.abs(librosa.stft(X))
            chroma_feat = librosa.feature.chroma_stft(S=stft, sr=sample_rate, n_chroma=12)
            features.append(np.mean(chroma_feat.T, axis=0))
            features.append(np.std(chroma_feat.T, axis=0))
        
        if mel:
            mel_feat = librosa.feature.melspectrogram(y=X, sr=sample_rate, n_mels=128)
            mel_db = librosa.power_to_db(mel_feat, ref=np.max)
            features.append(np.mean(mel_db.T, axis=0))
        
        if zcr:
            zcr_feat = librosa.feature.zero_crossing_rate(X)
            features.append(np.array([np.mean(zcr_feat), np.std(zcr_feat)]))
        
        if rms:
            rms_feat = librosa.feature.rms(y=X)
            features.append(np.array([np.mean(rms_feat), np.std(rms_feat)]))
        
        return np.concatenate(features)
    
    except Exception as e:
        print(f"[ERROR] Feature extraction failed for {file_path}: {e}")
        return None


def get_features_shape(n_mfcc: int = 40) -> int:
    """Return the total number of features for a given n_mfcc."""
    mfcc_features = n_mfcc * 4   # mean, std, delta, delta2
    chroma_features = 12 * 2     # mean, std
    mel_features = 128           # mean of mel db
    zcr_features = 2             # mean, std
    rms_features = 2             # mean, std
    return mfcc_features + chroma_features + mel_features + zcr_features + rms_features


def load_ravdess_data(data_path: str, n_mfcc: int = 40):
    """
    Load and extract features from RAVDESS dataset.
    
    RAVDESS filename format:
    Modality-Vocal channel-Emotion-Intensity-Statement-Repetition-Actor.wav
    
    Args:
        data_path: Path to RAVDESS dataset directory
        n_mfcc: Number of MFCC coefficients
    
    Returns:
        X: Feature matrix (n_samples, n_features)
        y: Label vector (n_samples,)
        file_paths: List of processed file paths
    """
    X, y, file_paths = [], [], []
    
    print(f"[INFO] Loading RAVDESS dataset from: {data_path}")
    
    # Walk through all actor directories
    for root, dirs, files in os.walk(data_path):
        for file in sorted(files):
            if not file.endswith('.wav'):
                continue
            
            file_path = os.path.join(root, file)
            
            # Parse emotion from filename (3rd component, 1-indexed)
            parts = file.replace('.wav', '').split('-')
            if len(parts) < 3:
                continue
            
            emotion_code = parts[2]
            if emotion_code not in EMOTION_MAP:
                continue
            
            features = extract_features(file_path, n_mfcc=n_mfcc)
            if features is not None:
                X.append(features)
                y.append(EMOTIONS.index(EMOTION_MAP[emotion_code]))
                file_paths.append(file_path)
    
    X = np.array(X)
    y = np.array(y)
    
    print(f"[INFO] Loaded {len(X)} samples with {X.shape[1]} features each")
    print(f"[INFO] Class distribution: {dict(zip(*np.unique(y, return_counts=True)))}")
    
    return X, y, file_paths


def extract_spectrogram(file_path: str, img_size: tuple = (128, 128)) -> np.ndarray:
    """
    Extract mel spectrogram as 2D image for CNN input.
    
    Args:
        file_path: Path to audio file
        img_size: Output spectrogram size (height, width)
    
    Returns:
        2D numpy array of mel spectrogram
    """
    try:
        X, sr = librosa.load(file_path, res_type='kaiser_fast', duration=3.0)
        mel = librosa.feature.melspectrogram(y=X, sr=sr, n_mels=img_size[0])
        mel_db = librosa.power_to_db(mel, ref=np.max)
        
        # Resize to fixed size
        from scipy.ndimage import zoom
        zoom_factors = (img_size[0] / mel_db.shape[0], img_size[1] / mel_db.shape[1])
        mel_resized = zoom(mel_db, zoom_factors)
        
        # Normalize to [0, 1]
        mel_norm = (mel_resized - mel_resized.min()) / (mel_resized.max() - mel_resized.min() + 1e-8)
        return mel_norm
    
    except Exception as e:
        print(f"[ERROR] Spectrogram extraction failed for {file_path}: {e}")
        return None
