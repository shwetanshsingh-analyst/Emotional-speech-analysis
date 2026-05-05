"""
Deep Learning Models for Speech Emotion Recognition
Includes: MLP, CNN (1D), LSTM, Bidirectional LSTM, CNN-LSTM Hybrid
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model, regularizers
from tensorflow.keras.callbacks import (
    EarlyStopping, ModelCheckpoint, ReduceLROnPlateau, TensorBoard
)
import os


# ─────────────────────────────────────────────
# Model 1: Deep MLP (Baseline)
# ─────────────────────────────────────────────
def build_mlp(input_shape: int, num_classes: int, dropout_rate: float = 0.4) -> Model:
    """
    Multi-Layer Perceptron baseline model.
    Fast training, good baseline performance.
    """
    inputs = keras.Input(shape=(input_shape,), name='input_features')
    
    x = layers.Dense(512, activation='relu',
                     kernel_regularizer=regularizers.l2(1e-4))(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(dropout_rate)(x)
    
    x = layers.Dense(256, activation='relu',
                     kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(dropout_rate)(x)
    
    x = layers.Dense(128, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(dropout_rate * 0.75)(x)
    
    x = layers.Dense(64, activation='relu')(x)
    outputs = layers.Dense(num_classes, activation='softmax', name='output')(x)
    
    model = Model(inputs, outputs, name='MLP_Baseline')
    return model


# ─────────────────────────────────────────────
# Model 2: 1D CNN
# ─────────────────────────────────────────────
def build_cnn1d(input_shape: tuple, num_classes: int, dropout_rate: float = 0.4) -> Model:
    """
    1D Convolutional Neural Network for sequence features.
    input_shape: (timesteps, features)
    """
    inputs = keras.Input(shape=input_shape, name='input_sequence')
    
    # Block 1
    x = layers.Conv1D(64, kernel_size=5, padding='same', activation='relu')(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Conv1D(64, kernel_size=5, padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(pool_size=2)(x)
    x = layers.Dropout(dropout_rate * 0.5)(x)
    
    # Block 2
    x = layers.Conv1D(128, kernel_size=3, padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv1D(128, kernel_size=3, padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(pool_size=2)(x)
    x = layers.Dropout(dropout_rate * 0.5)(x)
    
    # Block 3
    x = layers.Conv1D(256, kernel_size=3, padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dropout(dropout_rate)(x)
    
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(dropout_rate * 0.5)(x)
    outputs = layers.Dense(num_classes, activation='softmax', name='output')(x)
    
    model = Model(inputs, outputs, name='CNN1D')
    return model


# ─────────────────────────────────────────────
# Model 3: Bidirectional LSTM
# ─────────────────────────────────────────────
def build_bilstm(input_shape: tuple, num_classes: int, dropout_rate: float = 0.4) -> Model:
    """
    Bidirectional LSTM for temporal emotion patterns.
    input_shape: (timesteps, features)
    """
    inputs = keras.Input(shape=input_shape, name='input_sequence')
    
    x = layers.Bidirectional(
        layers.LSTM(128, return_sequences=True, dropout=0.2, recurrent_dropout=0.2)
    )(inputs)
    x = layers.BatchNormalization()(x)
    
    x = layers.Bidirectional(
        layers.LSTM(64, return_sequences=True, dropout=0.2, recurrent_dropout=0.2)
    )(x)
    x = layers.BatchNormalization()(x)
    
    x = layers.Bidirectional(
        layers.LSTM(32, return_sequences=False, dropout=0.2)
    )(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(dropout_rate)(x)
    
    x = layers.Dense(64, activation='relu')(x)
    outputs = layers.Dense(num_classes, activation='softmax', name='output')(x)
    
    model = Model(inputs, outputs, name='BiLSTM')
    return model


# ─────────────────────────────────────────────
# Model 4: CNN-LSTM Hybrid (Best performer)
# ─────────────────────────────────────────────
def build_cnn_lstm(input_shape: tuple, num_classes: int, dropout_rate: float = 0.35) -> Model:
    """
    CNN-LSTM Hybrid: CNN extracts local features, LSTM captures temporal dependencies.
    input_shape: (timesteps, features)
    
    This is the recommended model for best accuracy.
    """
    inputs = keras.Input(shape=input_shape, name='input_sequence')
    
    # CNN Feature Extraction
    x = layers.Conv1D(64, kernel_size=3, padding='same', activation='relu')(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Conv1D(128, kernel_size=3, padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(pool_size=2)(x)
    x = layers.Dropout(dropout_rate * 0.5)(x)
    
    x = layers.Conv1D(256, kernel_size=3, padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(pool_size=2)(x)
    x = layers.Dropout(dropout_rate * 0.5)(x)
    
    # LSTM Temporal Modeling
    x = layers.Bidirectional(layers.LSTM(128, return_sequences=True, dropout=0.2))(x)
    x = layers.Bidirectional(layers.LSTM(64, return_sequences=False, dropout=0.2))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(dropout_rate)(x)
    
    # Dense Classifier
    x = layers.Dense(256, activation='relu',
                     kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(dropout_rate)(x)
    x = layers.Dense(128, activation='relu')(x)
    outputs = layers.Dense(num_classes, activation='softmax', name='output')(x)
    
    model = Model(inputs, outputs, name='CNN_LSTM_Hybrid')
    return model


# ─────────────────────────────────────────────
# Model 5: Attention-based CNN-LSTM
# ─────────────────────────────────────────────
class AttentionLayer(layers.Layer):
    """Custom attention mechanism for temporal weighting."""
    
    def __init__(self, **kwargs):
        super(AttentionLayer, self).__init__(**kwargs)
    
    def build(self, input_shape):
        self.W = self.add_weight(
            name='attention_weight',
            shape=(input_shape[-1], 1),
            initializer='glorot_uniform',
            trainable=True
        )
        self.b = self.add_weight(
            name='attention_bias',
            shape=(1,),
            initializer='zeros',
            trainable=True
        )
        super(AttentionLayer, self).build(input_shape)
    
    def call(self, x):
        e = tf.nn.tanh(tf.tensordot(x, self.W, axes=1) + self.b)
        a = tf.nn.softmax(e, axis=1)
        output = x * a
        return tf.reduce_sum(output, axis=1)
    
    def get_config(self):
        return super(AttentionLayer, self).get_config()


def build_attention_cnn_lstm(input_shape: tuple, num_classes: int,
                              dropout_rate: float = 0.35) -> Model:
    """
    Attention-based CNN-LSTM: Most advanced model with self-attention.
    Best for capturing emotionally salient time segments.
    """
    inputs = keras.Input(shape=input_shape, name='input_sequence')
    
    # Multi-scale CNN
    conv3 = layers.Conv1D(64, kernel_size=3, padding='same', activation='relu')(inputs)
    conv5 = layers.Conv1D(64, kernel_size=5, padding='same', activation='relu')(inputs)
    conv7 = layers.Conv1D(64, kernel_size=7, padding='same', activation='relu')(inputs)
    x = layers.Concatenate()([conv3, conv5, conv7])
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(pool_size=2)(x)
    
    x = layers.Conv1D(256, kernel_size=3, padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(pool_size=2)(x)
    x = layers.Dropout(dropout_rate * 0.5)(x)
    
    # Bidirectional LSTM
    x = layers.Bidirectional(layers.LSTM(128, return_sequences=True, dropout=0.2))(x)
    x = layers.BatchNormalization()(x)
    
    # Attention
    attended = AttentionLayer(name='attention')(x)
    
    # Also get LSTM final state
    lstm_out = layers.Bidirectional(layers.LSTM(64, return_sequences=False, dropout=0.2))(x)
    
    # Merge attention + lstm
    x = layers.Concatenate()([attended, lstm_out])
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(dropout_rate)(x)
    
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(dropout_rate)(x)
    x = layers.Dense(128, activation='relu')(x)
    outputs = layers.Dense(num_classes, activation='softmax', name='output')(x)
    
    model = Model(inputs, outputs, name='Attention_CNN_LSTM')
    return model


# ─────────────────────────────────────────────
# Training Utilities
# ─────────────────────────────────────────────
def get_callbacks(model_name: str, checkpoint_dir: str = 'checkpoints',
                  patience: int = 15) -> list:
    """Return training callbacks."""
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    return [
        EarlyStopping(
            monitor='val_accuracy',
            patience=patience,
            restore_best_weights=True,
            verbose=1
        ),
        ModelCheckpoint(
            filepath=os.path.join(checkpoint_dir, f'{model_name}_best.h5'),
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=7,
            min_lr=1e-6,
            verbose=1
        )
    ]


def compile_model(model: Model, learning_rate: float = 1e-3) -> Model:
    """Compile model with Adam optimizer."""
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return model
