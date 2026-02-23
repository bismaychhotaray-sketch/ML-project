"""
Phase 4: Support Vector Machine (SVM)
-------------------------------------
Student Name: Ayush Sinha | Roll No: 23052959
Objective: Train SVM, tune using Validation Set, compare with Random Forest. [cite: 45-49]
"""

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import PredefinedSplit, GridSearchCV

# ==========================================
# 👇 USER CONFIGURATION
# ==========================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "project_data", "processed_data.pkl")
IMAGE_DIR = os.path.join(BASE_DIR, "project_images")
MODEL_DIR = os.path.join(BASE_DIR, "project_data")

# Ensure directories exist
os.makedirs(IMAGE_DIR, exist_ok=True)
# ==========================================

def load_data():
    print("Step 1: Loading processed data...")
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"❌ Data file not found at {DATA_PATH}. Run Phase 1 first!")
    return joblib.load(DATA_PATH)

def tune_svm_hyperparameters(data):
    print("\nStep 2: Hyperparameter Tuning (Grid Search)...")
    
    # --- UNIQUE TECHNICAL IMPLEMENTATION ---
    # The prompt mandates using the VALIDATION SET for tuning.
    # Standard GridSearchCV uses random Cross-Validation (CV).
    # To strictly follow the rules, we use 'PredefinedSplit' to force sklearn 
    # to train on X_train and validate ONLY on X_val.

    # 1. Combine Train and Val for the search wrapper
    X_combined = np.vstack((data['X_train'], data['X_val']))
    y_combined = np.concatenate((data['y_clf_train'], data['y_clf_val']))
    
    # 2. Create a "split" array: 
    # -1 means "Training Sample", 0 means "Validation Sample"
    # This tells GridSearchCV exactly which rows to use for validation.
    train_indices = np.full((data['X_train'].shape[0],), -1, dtype=int)
    val_indices = np.full((data['X_val'].shape[0],), 0, dtype=int)
    test_fold = np.concatenate((train_indices, val_indices))
    
    ps = PredefinedSplit(test_fold)
    
    # 3. Define Grid (C = Regularization, Gamma = Kernel Coefficient)
    # We use a smaller grid to keep execution fast (~1-2 mins)
    param_grid = {
        'C': [0.1, 1, 10, 100], 
        'gamma': [0.1, 0.01, 0.001],
        'kernel': ['rbf'] # RBF usually works best for non-linear housing data
    }
    
    svm = SVC(random_state=42)
    grid = GridSearchCV(svm, param_grid, cv=ps, scoring='accuracy', verbose=1)
    
    print("   Running Grid Search on Train+Val set...")
    grid.fit(X_combined, y_combined)
    
    print(f"   ✅ Best Parameters found: {grid.best_params_}")
    print(f"   ✅ Best Validation Accuracy: {grid.best_score_:.4f}")
    
    return grid

def plot_tuning_heatmap(grid_result):
    print("\nStep 3: Visualizing Hyperparameter Search...")
    # Extract results
    results_df = pd.DataFrame(grid_result.cv_results_)
    # Pivot to create a matrix: C (rows) x Gamma (columns)
    heatmap_data = results_df.pivot(index='param_C', columns='param_gamma', values='mean_test_score')
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(heatmap_data, annot=True, cmap='viridis', fmt='.3f')
    plt.title('SVM Hyperparameter Tuning\n(Validation Accuracy)')
    plt.xlabel('Gamma')
    plt.ylabel('C (Regularization)')
    
    save_path = os.path.join(IMAGE_DIR, "4_SVM_Tuning_Heatmap.png")
    plt.savefig(save_path, dpi=300)
    print(f"   ✅ Heatmap saved to: {save_path}")

def compare_models(svm_model, data):
    print("\nStep 4: Comparing SVM vs Random Forest...")
    
    # Evaluate SVM on Test Set
    svm_pred = svm_model.predict(data['X_test'])
    svm_acc = accuracy_score(data['y_clf_test'], svm_pred)
    print(f"   SVM Test Accuracy: {svm_acc:.4f}")
    
    # Load RF Model (from Phase 3)
    rf_path = os.path.join(MODEL_DIR, "best_classification_model.pkl")
    if os.path.exists(rf_path):
        rf_model = joblib.load(rf_path)
        rf_pred = rf_model.predict(data['X_test'])
        rf_acc = accuracy_score(data['y_clf_test'], rf_pred)
        print(f"   Random Forest Test Accuracy: {rf_acc:.4f}")
        
        # Plot Comparison
        plt.figure(figsize=(8, 5))
        models = ['SVM (RBF)', 'Random Forest']
        accs = [svm_acc, rf_acc]
        bars = plt.bar(models, accs, color=['#4c72b0', '#55a868'])
        plt.ylim(0.5, 1.0)
        plt.title('Model Comparison (Test Set)')
        plt.ylabel('Accuracy')
        
        # Add labels on top of bars
        for bar in bars:
            yval = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2, yval + 0.01, f"{yval:.2%}", ha='center', va='bottom')
            
        save_path = os.path.join(IMAGE_DIR, "4_Model_Comparison.png")
        plt.savefig(save_path, dpi=300)
        print(f"   ✅ Comparison Plot saved to: {save_path}")
    else:
        print("   ⚠️ Random Forest model not found. Skipping comparison plot.")

    return svm_acc

if __name__ == "__main__":
    data = load_data()
    
    # 1. Tune Hyperparameters
    grid_search = tune_svm_hyperparameters(data)
    
    # 2. Visualize Tuning
    plot_tuning_heatmap(grid_search)
    
    # 3. Final Evaluation & Comparison
    best_svm = grid_search.best_estimator_
    compare_models(best_svm, data)
    
    # 4. Save Best SVM
    joblib.dump(best_svm, os.path.join(MODEL_DIR, "best_svm_model.pkl"))
    print("\n🎉 Phase 4 Complete!")