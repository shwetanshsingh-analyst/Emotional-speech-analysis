"""
Flask Web Application for Speech Emotion Recognition
Supports: file upload, live microphone recording, real-time WebSocket updates
"""

import os
import sys
import json
import numpy as np
import librosa
import joblib
import warnings
warnings.filterwarnings('ignore')

from flask import Flask, render_template, request, jsonify, send_from_directory
from flask_cors import CORS
from flask_socketio import SocketIO, emit
from werkzeug.utils import secure_filename

# Local imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils.feature_extraction import extract_features, EMOTIONS, EMOTION_COLORS, NUM_CLASSES

# ─── App Configuration ────────────────────────────────────────────────
app = Flask(__name__)
app.config['SECRET_KEY'] = os.environ.get('SECRET_KEY', 'ser-secret-2024')
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max
app.config['UPLOAD_FOLDER'] = 'uploads'

CORS(app)
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='eventlet')

ALLOWED_EXTENSIONS = {'wav', 'mp3', 'ogg', 'flac', 'm4a'}
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# ─── Model Loading ────────────────────────────────────────────────────
model = None
scaler = None
metadata = None

def load_model():
    """Load the trained model and scaler."""
    global model, scaler, metadata
    
    try:
        import tensorflow as tf
        from tensorflow.keras.models import load_model as keras_load_model
        from models.model_definitions import AttentionLayer
        
        model_path = 'saved_models/attention_final.h5'
        if not os.path.exists(model_path):
            model_path = 'saved_models/cnn_lstm_final.h5'
        if not os.path.exists(model_path):
            # Try any .h5 file
            saved_dir = 'saved_models'
            if os.path.exists(saved_dir):
                h5_files = [f for f in os.listdir(saved_dir) if f.endswith('.h5') and 'checkpoint' not in f.lower()]
                if h5_files:
                    model_path = os.path.join(saved_dir, h5_files[0])
        
        if os.path.exists(model_path):
            model = keras_load_model(
                model_path,
                custom_objects={'AttentionLayer': AttentionLayer}
            )
            print(f"[INFO] Model loaded from {model_path}")
        else:
            print("[WARNING] No trained model found. Using demo mode.")
        
        scaler_path = 'saved_models/scaler.pkl'
        if os.path.exists(scaler_path):
            scaler = joblib.load(scaler_path)
            print("[INFO] Scaler loaded.")
        
        meta_path = 'saved_models/metadata.json'
        if os.path.exists(meta_path):
            with open(meta_path) as f:
                metadata = json.load(f)
            print(f"[INFO] Metadata loaded. Model accuracy: {metadata.get('test_accuracy', 'N/A')}")
    
    except Exception as e:
        print(f"[WARNING] Model loading failed: {e}")
        print("[INFO] Running in demo mode.")


def allowed_file(filename: str) -> bool:
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def predict_emotion(file_path: str) -> dict:
    """
    Predict emotion from audio file.
    Returns dict with emotion, confidence, all probabilities.
    """
    # Extract features
    features = extract_features(file_path, n_mfcc=40)
    
    if features is None:
        return {'error': 'Feature extraction failed. Ensure the audio file is valid.'}
    
    if model is None or scaler is None:
        # Demo mode: return random predictions for testing UI
        import random
        probs = np.random.dirichlet(np.ones(NUM_CLASSES) * 0.5)
        predicted_idx = int(np.argmax(probs))
        return {
            'emotion': EMOTIONS[predicted_idx],
            'confidence': float(probs[predicted_idx]),
            'probabilities': {EMOTIONS[i]: float(probs[i]) for i in range(NUM_CLASSES)},
            'color': EMOTION_COLORS[EMOTIONS[predicted_idx]],
            'demo_mode': True
        }
    
    try:
        # Scale features
        features_scaled = scaler.transform(features.reshape(1, -1))
        
        # Reshape for sequence models if needed
        if len(model.input_shape) == 3:
            timesteps = metadata.get('timesteps', 10) if metadata else 10
            n_features = features_scaled.shape[1]
            features_per_step = n_features // timesteps
            features_scaled = features_scaled[:, :timesteps * features_per_step]
            features_scaled = features_scaled.reshape(1, timesteps, features_per_step)
        
        # Predict
        probs = model.predict(features_scaled, verbose=0)[0]
        predicted_idx = int(np.argmax(probs))
        emotion = EMOTIONS[predicted_idx]
        
        # Get audio stats
        y, sr = librosa.load(file_path, duration=3.0)
        duration = librosa.get_duration(y=y, sr=sr)
        
        return {
            'emotion': emotion,
            'confidence': float(probs[predicted_idx]),
            'probabilities': {EMOTIONS[i]: float(probs[i]) for i in range(NUM_CLASSES)},
            'color': EMOTION_COLORS[emotion],
            'duration': round(float(duration), 2),
            'sample_rate': int(sr),
            'demo_mode': False
        }
    
    except Exception as e:
        return {'error': f'Prediction failed: {str(e)}'}


# ─── Routes ───────────────────────────────────────────────────────────

@app.route('/')
def index():
    model_info = {
        'loaded': model is not None,
        'accuracy': f"{metadata['test_accuracy']*100:.1f}%" if metadata else 'N/A',
        'model_name': metadata.get('model_name', 'N/A').upper().replace('_', '-') if metadata else 'N/A'
    }
    return render_template('index.html', model_info=model_info)


@app.route('/api/predict', methods=['POST'])
def predict():
    """Predict emotion from uploaded audio file."""
    if 'audio' not in request.files:
        return jsonify({'error': 'No audio file provided'}), 400
    
    file = request.files['audio']
    
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    if not allowed_file(file.filename):
        return jsonify({'error': f'File type not allowed. Use: {", ".join(ALLOWED_EXTENSIONS)}'}), 400
    
    try:
        filename = secure_filename(file.filename)
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(file_path)
        
        result = predict_emotion(file_path)
        
        # Clean up uploaded file
        try:
            os.remove(file_path)
        except:
            pass
        
        return jsonify(result)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/predict_blob', methods=['POST'])
def predict_blob():
    """Predict emotion from recorded audio blob (microphone)."""
    if 'audio' not in request.files:
        return jsonify({'error': 'No audio data received'}), 400
    
    audio_file = request.files['audio']
    
    try:
        import tempfile
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp:
            audio_file.save(tmp.name)
            result = predict_emotion(tmp.name)
        
        try:
            os.unlink(tmp.name)
        except:
            pass
        
        return jsonify(result)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/model_info')
def model_info():
    """Get model information."""
    return jsonify({
        'loaded': model is not None,
        'metadata': metadata,
        'emotions': EMOTIONS,
        'colors': EMOTION_COLORS
    })


@app.route('/api/emotions')
def get_emotions():
    """Get list of supported emotions."""
    return jsonify({'emotions': EMOTIONS, 'colors': EMOTION_COLORS})


# ─── WebSocket Events ─────────────────────────────────────────────────

@socketio.on('connect')
def handle_connect():
    emit('status', {'message': 'Connected to SER Server', 'model_loaded': model is not None})


@socketio.on('audio_chunk')
def handle_audio_chunk(data):
    """Handle real-time audio chunk for streaming prediction."""
    try:
        import tempfile, base64
        
        audio_bytes = base64.b64decode(data['audio'])
        
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name
        
        result = predict_emotion(tmp_path)
        
        try:
            os.unlink(tmp_path)
        except:
            pass
        
        emit('prediction', result)
    
    except Exception as e:
        emit('error', {'message': str(e)})


# ─── Main ─────────────────────────────────────────────────────────────

if __name__ == '__main__':
    load_model()
    print("\n[INFO] Starting Speech Emotion Recognition Server...")
    print("[INFO] Open http://localhost:5000 in your browser\n")
    socketio.run(app, host='0.0.0.0', port=5001, debug=False)
