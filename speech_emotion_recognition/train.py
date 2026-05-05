"""
Training Script for Speech Emotion Recognition
Trains CNN-LSTM and Attention models on RAVDESS dataset
Usage: python train.py --data_path /path/to/RAVDESS --model cnn_lstm
"""

import os
import sys
import argparse
import numpy as np
import joblib
import json
import warnings
warnings.filterwarnings('ignore')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, confusion_matrix

import tensorflow as tf
from tensorflow import keras

# Local imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.feature_extraction import (
    load_ravdess_data, EMOTIONS, NUM_CLASSES, get_features_shape
)
from models.model_definitions import (
    build_mlp, build_cnn1d, build_bilstm, build_cnn_lstm,
    build_attention_cnn_lstm, get_callbacks, compile_model
)


def set_seeds(seed: int = 42):
    np.random.seed(seed)
    tf.random.set_seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)


def augment_features(X: np.ndarray, noise_factor: float = 0.005) -> np.ndarray:
    """Light feature-level augmentation by adding Gaussian noise."""
    noise = np.random.normal(0, noise_factor, X.shape)
    return X + noise


def reshape_for_sequence(X: np.ndarray, timesteps: int = 10) -> np.ndarray:
    """Reshape flat features into (samples, timesteps, features_per_step)."""
    n_features = X.shape[1]
    features_per_step = n_features // timesteps
    X_seq = X[:, :timesteps * features_per_step]
    return X_seq.reshape(-1, timesteps, features_per_step)


def plot_training_history(history, model_name: str, save_dir: str = 'results'):
    """Plot and save training accuracy/loss curves."""
    os.makedirs(save_dir, exist_ok=True)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f'{model_name} Training History', fontsize=14, fontweight='bold')
    
    # Accuracy
    axes[0].plot(history.history['accuracy'], label='Train Accuracy', color='#6366F1', linewidth=2)
    axes[0].plot(history.history['val_accuracy'], label='Val Accuracy', color='#F59E0B', linewidth=2)
    axes[0].set_title('Accuracy')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Loss
    axes[1].plot(history.history['loss'], label='Train Loss', color='#6366F1', linewidth=2)
    axes[1].plot(history.history['val_loss'], label='Val Loss', color='#F59E0B', linewidth=2)
    axes[1].set_title('Loss')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f'{model_name}_training_history.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[INFO] Training history saved to {save_dir}/")


def plot_confusion_matrix(y_true, y_pred, model_name: str, save_dir: str = 'results'):
    """Plot and save confusion matrix."""
    os.makedirs(save_dir, exist_ok=True)
    
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        cm_norm, annot=True, fmt='.2f', cmap='Blues',
        xticklabels=EMOTIONS, yticklabels=EMOTIONS,
        ax=ax, linewidths=0.5
    )
    ax.set_title(f'{model_name} Confusion Matrix (Normalized)', fontsize=13, fontweight='bold')
    ax.set_ylabel('True Label')
    ax.set_xlabel('Predicted Label')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f'{model_name}_confusion_matrix.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[INFO] Confusion matrix saved to {save_dir}/")


def train(args):
    set_seeds(42)
    
    print("\n" + "="*60)
    print("  SPEECH EMOTION RECOGNITION - TRAINING")
    print("="*60)
    
    # ── 1. Load Data ──────────────────────────────────────────
    X, y, file_paths = load_ravdess_data(args.data_path, n_mfcc=40)
    
    if len(X) == 0:
        print("[ERROR] No data loaded! Check RAVDESS dataset path.")
        sys.exit(1)
    
    # ── 2. Augment training data ──────────────────────────────
    print(f"\n[INFO] Augmenting data with noise...")
    X_aug = augment_features(X)
    X_combined = np.vstack([X, X_aug])
    y_combined = np.concatenate([y, y])
    
    # ── 3. Scale Features ─────────────────────────────────────
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_combined)
    
    # Save scaler
    os.makedirs('saved_models', exist_ok=True)
    joblib.dump(scaler, 'saved_models/scaler.pkl')
    print(f"[INFO] Scaler saved to saved_models/scaler.pkl")
    
    # ── 4. Train/Val/Test Split ───────────────────────────────
    X_train, X_temp, y_train, y_temp = train_test_split(
        X_scaled, y_combined, test_size=0.3, random_state=42, stratify=y_combined
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
    )
    
    print(f"\n[INFO] Dataset splits:")
    print(f"  Train: {len(X_train)} samples")
    print(f"  Val:   {len(X_val)} samples")
    print(f"  Test:  {len(X_test)} samples")
    
    # ── 5. Build Model ────────────────────────────────────────
    print(f"\n[INFO] Building model: {args.model}")
    
    if args.model == 'mlp':
        model = build_mlp(X_train.shape[1], NUM_CLASSES)
        X_tr, X_v, X_te = X_train, X_val, X_test
    
    elif args.model in ['cnn1d', 'bilstm', 'cnn_lstm', 'attention']:
        timesteps = 10
        X_tr = reshape_for_sequence(X_train, timesteps)
        X_v = reshape_for_sequence(X_val, timesteps)
        X_te = reshape_for_sequence(X_test, timesteps)
        input_shape = X_tr.shape[1:]
        
        if args.model == 'cnn1d':
            model = build_cnn1d(input_shape, NUM_CLASSES)
        elif args.model == 'bilstm':
            model = build_bilstm(input_shape, NUM_CLASSES)
        elif args.model == 'cnn_lstm':
            model = build_cnn_lstm(input_shape, NUM_CLASSES)
        elif args.model == 'attention':
            model = build_attention_cnn_lstm(input_shape, NUM_CLASSES)
    else:
        print(f"[ERROR] Unknown model: {args.model}")
        sys.exit(1)
    
    model = compile_model(model, learning_rate=args.lr)
    model.summary()
    
    # ── 6. Train ──────────────────────────────────────────────
    print(f"\n[INFO] Training for up to {args.epochs} epochs...")
    callbacks = get_callbacks(args.model, checkpoint_dir='saved_models/checkpoints')
    
    history = model.fit(
        X_tr, y_train,
        validation_data=(X_v, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        verbose=1
    )
    
    # ── 7. Evaluate ───────────────────────────────────────────
    print("\n[INFO] Evaluating on test set...")
    test_loss, test_acc = model.evaluate(X_te, y_test, verbose=0)
    print(f"\n  Test Accuracy: {test_acc:.4f} ({test_acc*100:.2f}%)")
    print(f"  Test Loss:     {test_loss:.4f}")
    
    y_pred = np.argmax(model.predict(X_te, verbose=0), axis=1)
    
    print("\n  Classification Report:")
    print(classification_report(y_test, y_pred, target_names=EMOTIONS))
    
    # ── 8. Save Results ───────────────────────────────────────
    os.makedirs('results', exist_ok=True)
    
    plot_training_history(history, args.model)
    plot_confusion_matrix(y_test, y_pred, args.model)
    
    # Save model
    model_path = f'saved_models/{args.model}_final.h5'
    model.save(model_path)
    print(f"\n[INFO] Model saved: {model_path}")
    
    # Save metadata
    metadata = {
        'model_name': args.model,
        'test_accuracy': float(test_acc),
        'test_loss': float(test_loss),
        'num_classes': NUM_CLASSES,
        'emotions': EMOTIONS,
        'feature_shape': int(X_train.shape[1]),
        'timesteps': 10 if args.model != 'mlp' else None
    }
    with open('saved_models/metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print("\n" + "="*60)
    print(f"  TRAINING COMPLETE! Accuracy: {test_acc*100:.2f}%")
    print("="*60 + "\n")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train Speech Emotion Recognition Model')
    parser.add_argument('--data_path', type=str, required=True,
                        help='Path to RAVDESS dataset directory')
    parser.add_argument('--model', type=str, default='attention',
                        choices=['mlp', 'cnn1d', 'bilstm', 'cnn_lstm', 'attention'],
                        help='Model architecture to use')
    parser.add_argument('--epochs', type=int, default=100,
                        help='Maximum training epochs')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Training batch size')
    parser.add_argument('--lr', type=float, default=1e-3,
                        help='Initial learning rate')
    
    args = parser.parse_args()
    train(args)
