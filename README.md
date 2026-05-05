# 🎙 Speech Emotion Recognition (SER)
### Deep Learning · RAVDESS Dataset · CNN-LSTM + Attention

---

## 📌 Project Overview

Detects **8 emotions** from speech audio using deep learning:
`neutral · calm · happy · sad · angry · fearful · disgust · surprised`

**Dataset:** [RAVDESS on Kaggle](https://www.kaggle.com/datasets/uwrfkaggler/ravdess-emotional-speech-audio)  
**Models:** CNN-1D | BiLSTM | CNN-LSTM | **Attention-CNN-LSTM** (best)  
**Tech Stack:** Python · TensorFlow/Keras · Librosa · Flask · WebSockets

---

## 📁 Project Structure

```
speech_emotion_recognition/
├── app.py                    # Flask web server (main entry point)
├── train.py                  # Training script
├── requirements.txt          # Python dependencies
│
├── models/
│   └── model_definitions.py  # MLP, CNN1D, BiLSTM, CNN-LSTM, Attention
│
├── utils/
│   └── feature_extraction.py # MFCC, Chroma, Mel, ZCR, RMS features
│
├── notebooks/
│   └── SER_Analysis.ipynb    # EDA + Training notebook
│
├── templates/
│   └── index.html            # Web UI
│
├── static/
│   ├── css/style.css         # Styling
│   └── js/app.js             # Frontend logic
│
├── saved_models/             # (Created after training)
│   ├── attention_final.h5
│   ├── scaler.pkl
│   └── metadata.json
│
└── results/                  # (Created after training)
    ├── confusion_matrix.png
    └── training_history.png
```

---

## ⚙️ Setup & Installation

### 1. Clone / Extract Project
```bash
cd speech_emotion_recognition
```

### 2. Create Virtual Environment
```bash
python -m venv venv
source venv/bin/activate        # Linux/Mac
venv\Scripts\activate           # Windows
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

---

## 📥 Download RAVDESS Dataset

1. Go to: https://www.kaggle.com/datasets/uwrfkaggler/ravdess-emotional-speech-audio
2. Download and extract the dataset
3. Note the path (e.g., `/data/RAVDESS/`)

The folder structure should be:
```
RAVDESS/
├── Actor_01/
│   ├── 03-01-01-01-01-01-01.wav
│   ├── 03-01-02-01-01-01-01.wav
│   └── ...
├── Actor_02/
└── ...
```

---

## 🚀 Training

### Quick Training (Recommended)
```bash
python train.py --data_path /path/to/RAVDESS --model attention
```

### All Options
```bash
python train.py \
  --data_path /path/to/RAVDESS \
  --model attention \        # mlp | cnn1d | bilstm | cnn_lstm | attention
  --epochs 100 \
  --batch_size 32 \
  --lr 0.001
```

### Using the Notebook
```bash
cd notebooks
jupyter notebook SER_Analysis.ipynb
```
Update `DATA_PATH` in the notebook and run all cells.

---

## 🌐 Running the Web App

### Start the Server
```bash
python app.py
```

Then open: **http://localhost:5000**

### Features
- 📁 **Upload Audio** — analyze WAV/MP3/OGG/FLAC files
- 🎙 **Live Microphone** — record and analyze in real-time
- 📊 **Probability Bars** — see confidence for all 8 emotions
- 📋 **History** — track all past analyses
- 🌐 **WebSocket** — real-time updates via Flask-SocketIO

---

## ☁️ Deployment (Hosting)

### Option 1: Render (Free)
1. Push to GitHub
2. Go to https://render.com → New Web Service
3. Connect your repo
4. Build command: `pip install -r requirements.txt`
5. Start command: `gunicorn --worker-class eventlet -w 1 app:app`

### Option 2: Railway
```bash
# Install Railway CLI
npm install -g @railway/cli
railway login
railway init
railway up
```

### Option 3: Local with ngrok
```bash
pip install pyngrok
python app.py &
ngrok http 5000
```

### Procfile (for Heroku/Render)
```
web: gunicorn --worker-class eventlet -w 1 --bind 0.0.0.0:$PORT app:app
```

---

## 🧠 Model Architecture

### Attention-CNN-LSTM (Best Model)
```
Input (10, 29)
    ↓
Multi-scale CNN [kernel=3,5,7] → Concat → BatchNorm → MaxPool
    ↓
Conv1D(256) → BatchNorm → MaxPool → Dropout
    ↓
BiLSTM(128) → BatchNorm
    ↓
AttentionLayer  +  BiLSTM(64)
    ↓
Concatenate → BatchNorm → Dropout
    ↓
Dense(256) → Dense(128) → Dense(8, softmax)
```

### Feature Vector (292 features)
| Feature | Count |
|---------|-------|
| MFCC mean (40) | 40 |
| MFCC std (40)  | 40 |
| MFCC delta     | 40 |
| MFCC delta2    | 40 |
| Chroma mean    | 12 |
| Chroma std     | 12 |
| Mel Spectrogram mean | 128 |
| ZCR mean+std   | 2 |
| RMS mean+std   | 2 |
| **Total**      | **292** |

---

## 📈 Expected Results

| Model | Val Accuracy |
|-------|-------------|
| MLP Baseline | ~55-60% |
| CNN-1D | ~62-68% |
| BiLSTM | ~64-70% |
| CNN-LSTM | ~68-74% |
| **Attention-CNN-LSTM** | **~72-78%** |

*Results vary based on training duration and data augmentation.*

---

## 📝 Notes

- **Demo Mode**: If no trained model is found, the app runs in demo mode with random predictions for UI testing
- **Audio Length**: Clips are trimmed to 3 seconds for consistent feature extraction
- **Best Results**: Use clear, high-quality WAV recordings (44100 Hz, 16-bit)

---

*Project by: [Your Name] · Dataset: RAVDESS · Framework: TensorFlow/Keras*
