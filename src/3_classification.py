"""
Phase 3: Classification Models
------------------------------
Student Name: Ayush Sinha | Roll No: 23052959
Objective: Train Logistic Regression, Decision Tree, Random Forest. [cite: 42-44]
"""

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Models
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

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

def train_and_evaluate(model, name, data):
    print(f"\nTraining {name}...")
    X_train = data['X_train']
    y_train = data['y_clf_train'] # Using Classification Target (Low/Med/High)
    X_val = data['X_val']
    y_val = data['y_clf_val']

    # Train
    model.fit(X_train, y_train)
    
    # Validate
    val_pred = model.predict(X_val)
    val_acc = accuracy_score(y_val, val_pred)
    print(f"   ✅ {name} Validation Accuracy: {val_acc:.4f}")
    
    return model, val_acc

def plot_confusion_matrices(models, data):
    print("\nStep 3: Generating Confusion Matrices...")
    X_test = data['X_test']
    y_test = data['y_clf_test']
    class_names = ['Low', 'Medium', 'High']

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    for idx, (name, model) in enumerate(models.items()):
        y_pred = model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        
        # Plot Heatmap
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx],
                    xticklabels=class_names, yticklabels=class_names)
        axes[idx].set_title(f'{name}\nAccuracy: {accuracy_score(y_test, y_pred):.2f}')
        axes[idx].set_xlabel('Predicted')
        
        # Only set ylabel for first plot to keep it clean
        if idx == 0:
            axes[idx].set_ylabel('Actual')
        else:
            axes[idx].set_ylabel('')

    plt.tight_layout()
    save_path = os.path.join(IMAGE_DIR, "3_Confusion_Matrices.png")
    plt.savefig(save_path, dpi=300)
    print(f"   ✅ Saved Confusion Matrices to: {save_path}")

def plot_feature_importance(rf_model, feature_names):
    print("\nStep 4: Generating Feature Importance Plot...")
    importances = rf_model.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    plt.figure(figsize=(10, 6))
    plt.title("Feature Importance (Random Forest)")
    plt.bar(range(len(importances)), importances[indices], align="center", color='teal')
    plt.xticks(range(len(importances)), [feature_names[i] for i in indices], rotation=45, ha='right')
    plt.tight_layout()
    
    save_path = os.path.join(IMAGE_DIR, "3_Feature_Importance.png")
    plt.savefig(save_path, dpi=300)
    print(f"   ✅ Saved Feature Importance to: {save_path}")

if __name__ == "__main__":
    data = load_data()
    
    # 1. Define Models
    # Logistic Regression: Linear baseline
    # Decision Tree: Non-linear, captures complex rules
    # Random Forest: Ensemble, usually best performance
    models_to_train = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=10, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42)
    }
    
    trained_models = {}
    best_acc = 0
    best_model_name = ""
    best_model_obj = None

    # 2. Train Loop
    for name, model in models_to_train.items():
        trained_model, acc = train_and_evaluate(model, name, data)
        trained_models[name] = trained_model
        
        if acc > best_acc:
            best_acc = acc
            best_model_name = name
            best_model_obj = trained_model

    print("-" * 30)
    print(f"🏆 Best Model: {best_model_name} (Val Acc: {best_acc:.4f})")
    print("-" * 30)

    # 3. Save Best Model (for later use)
    joblib.dump(best_model_obj, os.path.join(MODEL_DIR, "best_classification_model.pkl"))

    # 4. Generate Visualizations (Test Set)
    plot_confusion_matrices(trained_models, data)
    
    # 5. Generate Feature Importance (Only for Random Forest)
    if "Random Forest" in trained_models:
        plot_feature_importance(trained_models["Random Forest"], data['feature_names'])
        
    # 6. Final Test Report for Best Model
    print(f"\n🔍 Detailed Report for {best_model_name} (Test Set):")
    final_pred = best_model_obj.predict(data['X_test'])
    print(classification_report(data['y_clf_test'], final_pred, target_names=['Low', 'Medium', 'High']))