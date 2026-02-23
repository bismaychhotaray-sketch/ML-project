"""
Phase 5: Neural Network (Deep Learning)
---------------------------------------
Student Name: Ayush Sinha | Roll No: 23052959
Objective: Train NN, use Early Stopping, plot Loss/Accuracy curves. [cite: 50-56]
"""

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, r2_score

# TensorFlow / Keras
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

# ==========================================
# 👇 USER CONFIGURATION
# ==========================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "project_data", "processed_data.pkl")
IMAGE_DIR = os.path.join(BASE_DIR, "project_images")
MODEL_DIR = os.path.join(BASE_DIR, "project_data")

# Ensure directories exist
os.makedirs(IMAGE_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
# ==========================================

def load_data():
    print("Step 1: Loading processed data...")
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"❌ Data file not found at {DATA_PATH}. Run Phase 1 first!")
    return joblib.load(DATA_PATH)

def build_model(input_dim):
    print("\nStep 2: Building Neural Network Architecture...")
    # Architecture: Input -> Hidden (64) -> Dropout -> Hidden (32) -> Output (1)
    # Using 'relu' activation for hidden layers (industry standard)
    model = Sequential([
        Dense(64, activation='relu', input_shape=(input_dim,)),
        Dropout(0.2), # Unique Touch: Prevents overfitting
        Dense(32, activation='relu'),
        Dense(1)      # Linear output for Regression
    ])
    
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    model.summary()
    return model

def train_model(model, data):
    print("\nStep 3: Training with Early Stopping...")
    
    # --- MANDATORY: Use Validation Set for Early Stopping  ---
    early_stop = EarlyStopping(
        monitor='val_loss', 
        patience=10, 
        restore_best_weights=True,
        verbose=1
    )
    
    history = model.fit(
        data['X_train'], data['y_reg_train'],
        validation_data=(data['X_val'], data['y_reg_val']),
        epochs=100,
        batch_size=32,
        callbacks=[early_stop],
        verbose=1
    )
    return history

def plot_training_history(history):
    print("\nStep 4: Generating Mandatory Loss Curves...")
    # Extract loss values
    loss = history.history['loss']
    val_loss = history.history['val_loss']
    epochs = range(1, len(loss) + 1)
    
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, loss, 'b-', label='Training Loss', linewidth=2)
    plt.plot(epochs, val_loss, 'r--', label='Validation Loss', linewidth=2)
    plt.title('Training vs Validation Loss (MSE)')
    plt.xlabel('Epochs')
    plt.ylabel('Loss (Mean Squared Error)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    save_path = os.path.join(IMAGE_DIR, "5_NN_Training_Loss.png")
    plt.savefig(save_path, dpi=300)
    print(f"   ✅ Loss Curve saved to: {save_path}")

def evaluate_model(model, data):
    print("\nStep 5: Final Evaluation on Test Set...")
    # Predict
    test_pred = model.predict(data['X_test']).flatten()
    
    # Metrics
    mse = mean_squared_error(data['y_reg_test'], test_pred)
    r2 = r2_score(data['y_reg_test'], test_pred)
    
    print("-" * 30)
    print(f"🏆 NEURAL NETWORK RESULTS")
    print(f"   Test MSE: {mse:.4f}")
    print(f"   Test R2:  {r2:.4f}")
    print("-" * 30)
    
    # Compare with Regression Baseline (Optional but good)
    # Visualizing Actual vs Predicted
    plt.figure(figsize=(8, 6))
    plt.scatter(data['y_reg_test'], test_pred, alpha=0.5, color='orange', edgecolors='k', s=20)
    plt.plot([data['y_reg_test'].min(), data['y_reg_test'].max()], 
             [data['y_reg_test'].min(), data['y_reg_test'].max()], 'r--', lw=2)
    plt.title(f'Neural Network: Actual vs Predicted (R²={r2:.2f})')
    plt.xlabel('Actual Value')
    plt.ylabel('Predicted Value')
    
    save_path = os.path.join(IMAGE_DIR, "5_NN_Actual_vs_Pred.png")
    plt.savefig(save_path, dpi=300)
    print(f"   ✅ Prediction Plot saved to: {save_path}")
    
    return model

if __name__ == "__main__":
    # 1. Load Data
    data = load_data()
    
    # 2. Build
    input_dim = data['X_train'].shape[1]
    model = build_model(input_dim)
    
    # 3. Train
    history = train_model(model, data)
    
    # 4. Plot History (Mandatory)
    plot_training_history(history)
    
    # 5. Evaluate
    final_model = evaluate_model(model, data)
    
    # 6. Save Model (Keras format)
    save_path = os.path.join(MODEL_DIR, "best_neural_network.keras")
    final_model.save(save_path)
    print(f"\n🎉 Phase 5 Complete! Model saved to {save_path}")