"""
Phase 1: Data Preprocessing & Exploratory Data Analysis (EDA)
-------------------------------------------------------------
Student Name: Ayush Sinha | Roll No: 23052959
Objective: Load data, engineer features, split (70/15/15), scale, and visualize.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder

# ==========================================
# 👇 USER CONFIGURATION (FILES & PATHS)
# ==========================================
# This gets the directory where THIS script is located
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Define folder names (They will be created right next to this script)
DATA_FOLDER_NAME = "project_data"
IMAGE_FOLDER_NAME = "project_images"

# Full Paths
DATA_PATH = os.path.join(BASE_DIR, DATA_FOLDER_NAME)
FIGURES_PATH = os.path.join(BASE_DIR, IMAGE_FOLDER_NAME)

# File Names
DATA_FILENAME = "processed_data.pkl"
IMAGE_FILENAME = "eda_summary.png"

# Ensure directories exist
os.makedirs(DATA_PATH, exist_ok=True)
os.makedirs(FIGURES_PATH, exist_ok=True)

# Random State for Reproducibility
RANDOM_STATE = 42
# ==========================================

def load_and_engineer_features():
    print("Step 1: Loading dataset...")
    data = fetch_california_housing(as_frame=True)
    df = data.frame
    
    # --- UNIQUE FEATURE ENGINEERING ---
    # Creating ratio features to capture density/quality
    df['Rooms_per_Household'] = df['AveRooms'] / df['AveOccup']
    df['Bedrooms_per_Room'] = df['AveBedrms'] / df['AveRooms']
    df['Population_per_Household'] = df['Population'] / df['AveOccup']
    
    return df

def create_classification_target(df):
    print("Step 2: Creating classification targets...")
    # [cite_start]--- MANDATORY REFORMULATION [cite: 27-30] ---
    # Convert MedHouseVal into 3 equal classes: Low, Medium, High
    df['Price_Category'] = pd.qcut(df['MedHouseVal'], q=3, labels=['Low', 'Medium', 'High'])
    
    le = LabelEncoder()
    df['Price_Class_Encoded'] = le.fit_transform(df['Price_Category'])
    
    print(f"   Class Distribution: {df['Price_Category'].value_counts().to_dict()}")
    return df

def perform_splitting(df):
    print("Step 3: Splitting data (70/15/15)...")
    # [cite_start]--- MANDATORY SPLIT: 70% Train, 15% Val, 15% Test [cite: 17-20] ---
    X = df.drop(columns=['MedHouseVal', 'Price_Category', 'Price_Class_Encoded'])
    y_reg = df['MedHouseVal']
    y_clf = df['Price_Class_Encoded']

    # 1. Split 70% Train vs 30% Temp
    X_train, X_temp, y_reg_train, y_reg_temp, y_clf_train, y_clf_temp = train_test_split(
        X, y_reg, y_clf, test_size=0.30, random_state=RANDOM_STATE
    )

    # 2. Split Temp into 50% Val and 50% Test (15% of total each)
    X_val, X_test, y_reg_val, y_reg_test, y_clf_val, y_clf_test = train_test_split(
        X_temp, y_reg_temp, y_clf_temp, test_size=0.50, random_state=RANDOM_STATE
    )
    
    print(f"   Train: {X_train.shape[0]} | Val: {X_val.shape[0]} | Test: {X_test.shape[0]}")
    
    return (X_train, X_val, X_test, 
            y_reg_train, y_reg_val, y_reg_test, 
            y_clf_train, y_clf_val, y_clf_test)

def scale_and_save(split_data):
    print("Step 4: Scaling and Saving...")
    X_train, X_val, X_test = split_data[0], split_data[1], split_data[2]
    
    # --- MANDATORY SCALING ---
    # Fit strictly on TRAIN set
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    
    # Save everything for next phases
    payload = {
        'X_train': X_train_scaled, 'X_val': X_val_scaled, 'X_test': X_test_scaled,
        'y_reg_train': split_data[3], 'y_reg_val': split_data[4], 'y_reg_test': split_data[5],
        'y_clf_train': split_data[6], 'y_clf_val': split_data[7], 'y_clf_test': split_data[8],
        'feature_names': split_data[0].columns,
        'scaler': scaler
    }
    
    full_save_path = os.path.join(DATA_PATH, DATA_FILENAME)
    joblib.dump(payload, full_save_path)
    print(f"   ✅ Data saved to: {full_save_path}")
    
    return X_train # Return unscaled X_train for visualization

def run_eda(X_train, y_train):
    print("Step 5: Generating EDA plots...")
    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(18, 6))

    # Plot 1: Target Histogram
    plt.subplot(1, 3, 1)
    sns.histplot(y_train, kde=True, color='teal', bins=30)
    plt.title('Distribution of Median House Value')
    plt.xlabel('Median Value ($100k)')

    # Plot 2: Geospatial Map
    plt.subplot(1, 3, 2)
    sc = plt.scatter(X_train['Longitude'], X_train['Latitude'], 
                     c=y_train, cmap='coolwarm', alpha=0.5, s=10)
    plt.colorbar(sc, label='Median House Value')
    plt.title('Geospatial Price Distribution')
    plt.xlabel('Longitude')
    plt.ylabel('Latitude')

    # Plot 3: Correlation Heatmap
    plt.subplot(1, 3, 3)
    train_full = X_train.copy()
    train_full['MedHouseVal'] = y_train
    corr = train_full.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, cmap='viridis', center=0, square=True, linewidths=.5, cbar_kws={"shrink": .5})
    plt.title('Feature Correlation Matrix')

    full_image_path = os.path.join(FIGURES_PATH, IMAGE_FILENAME)
    plt.tight_layout()
    plt.savefig(full_image_path, dpi=300)
    print(f"   ✅ EDA Plots saved to: {full_image_path}")
    # plt.show() 

if __name__ == "__main__":
    df = load_and_engineer_features()
    df = create_classification_target(df)
    split_data = perform_splitting(df)
    X_train_unscaled = scale_and_save(split_data)
    run_eda(X_train_unscaled, split_data[3])
    print("\n🎉 Phase 1 Complete!")