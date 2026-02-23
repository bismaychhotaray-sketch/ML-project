"""
Phase 2: Regression Analysis
----------------------------
Student Name: Ayush Sinha | Roll No: 23052959
[cite_start]Objective: Train Linear & Multiple Regression, validate, and test. [cite: 38-41]
"""

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# ==========================================
# 👇 USER CONFIGURATION
# ==========================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Input/Output Paths
DATA_PATH = os.path.join(BASE_DIR, "project_data", "processed_data.pkl")
IMAGE_PATH = os.path.join(BASE_DIR, "project_images", "2_Regression_Analysis.png")
MODEL_PATH = os.path.join(BASE_DIR, "project_data", "best_regression_model.pkl")

# Ensure directories exist
os.makedirs(os.path.dirname(IMAGE_PATH), exist_ok=True)
# ==========================================

def load_data():
    print("Step 1: Loading processed data...")
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"❌ Data file not found at {DATA_PATH}. Run Phase 1 first!")
        
    data = joblib.load(DATA_PATH)
    return data

def train_simple_regression(data):
    print("\nStep 2: Training Simple Linear Regression...")
    X_train = data['X_train']
    y_train = data['y_reg_train']
    y_val = data['y_reg_val']
    features = data['feature_names']

    # --- UNIQUE TOUCH: Smart Feature Selection ---
    # Instead of guessing, we calculate correlation to find the single best predictor.
    # We convert X_train back to DataFrame temporarily for correlation check
    df_temp = pd.DataFrame(X_train, columns=features)
    correlations = df_temp.corrwith(pd.Series(y_train, name='Target')).abs()
    best_feature_name = correlations.idxmax()
    best_feature_idx = list(features).index(best_feature_name)
    
    print(f"   🔹 Best Single Feature selected: '{best_feature_name}' (Corr: {correlations.max():.2f})")

    # Select only that column
    X_train_simple = X_train[:, [best_feature_idx]]
    X_val_simple = data['X_val'][:, [best_feature_idx]]

    # Train
    model = LinearRegression()
    model.fit(X_train_simple, y_train)
    
    # Validate
    val_pred = model.predict(X_val_simple)
    val_mse = mean_squared_error(y_val, val_pred)
    print(f"   Validation MSE (Simple): {val_mse:.4f}")
    
    return model, best_feature_idx, val_mse

def train_multiple_regression(data):
    print("\nStep 3: Training Multiple Linear Regression...")
    # Train on ALL features (including our new Ratio features)
    model = LinearRegression()
    model.fit(data['X_train'], data['y_reg_train'])
    
    # Validate
    val_pred = model.predict(data['X_val'])
    val_mse = mean_squared_error(data['y_reg_val'], val_pred)
    print(f"   Validation MSE (Multiple): {val_mse:.4f}")
    
    return model, val_mse

def final_evaluation(best_model, data, is_simple=False, feature_idx=None):
    print("\nStep 4: Final Evaluation on Test Set...")
    X_test = data['X_test']
    y_test = data['y_reg_test']
    
    # If simple, slice the test data
    if is_simple:
        X_test = X_test[:, [feature_idx]]

    # Predict
    test_pred = best_model.predict(X_test)
    
    # [cite_start]Metrics [cite: 40]
    mse = mean_squared_error(y_test, test_pred)
    r2 = r2_score(y_test, test_pred)
    
    print("-" * 30)
    print(f"🏆 FINAL TEST RESULTS")
    print(f"   MSE: {mse:.4f}")
    print(f"   R2 Score: {r2:.4f}")
    print("-" * 30)
    
    return test_pred, y_test, r2

def plot_results(y_test, y_pred, r2_score):
    print("Step 5: Generating Regression Plots...")
    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(14, 6))

    # [cite_start]Subplot 1: Actual vs Predicted [cite: 41]
    plt.subplot(1, 2, 1)
    plt.scatter(y_test, y_pred, alpha=0.5, color='royalblue', edgecolors='k', s=20)
    # Perfect prediction line
    min_val, max_val = min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Prediction')
    plt.title(f'Actual vs Predicted (R² = {r2_score:.2f})')
    plt.xlabel('Actual Price')
    plt.ylabel('Predicted Price')
    plt.legend()

    # Subplot 2: Residuals (Unique Touch)
    # This shows the error distribution. A bell curve is good!
    residuals = y_test - y_pred
    plt.subplot(1, 2, 2)
    sns.histplot(residuals, kde=True, color='purple', bins=30)
    plt.axvline(0, color='red', linestyle='--')
    plt.title('Residuals (Error) Distribution')
    plt.xlabel('Error (Actual - Predicted)')

    plt.tight_layout()
    plt.savefig(IMAGE_PATH, dpi=300)
    print(f"   ✅ Regression Plots saved to: {IMAGE_PATH}")
    # plt.show()

if __name__ == "__main__":
    # 1. Load Data
    data = load_data()
    
    # 2. Train Models
    simple_model, best_feat_idx, simple_mse = train_simple_regression(data)
    multi_model, multi_mse = train_multiple_regression(data)
    
    # 3. Compare & Select Best
    if multi_mse < simple_mse:
        print(f"\n✅ Multiple Regression Wins (Lower MSE: {multi_mse:.4f} vs {simple_mse:.4f})")
        best_model = multi_model
        is_simple = False
    else:
        print(f"\n✅ Simple Regression Wins (Unexpected!)")
        best_model = simple_model
        is_simple = True

    # 4. Save Best Model
    joblib.dump(best_model, MODEL_PATH)
    print(f"   Model saved to {MODEL_PATH}")

    # 5. Final Test & Plot
    test_pred, y_test, r2 = final_evaluation(best_model, data, is_simple, best_feat_idx)
    plot_results(y_test, test_pred, r2)