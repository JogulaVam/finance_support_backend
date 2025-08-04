import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

print("--- [Step 1/3] Starting Budget Prediction Model Training ---")

# --- Load Data ---
try:
    df = pd.read_csv('data.csv')
    print("Dataset 'your_financial_data.csv' loaded successfully.")
except FileNotFoundError:
    print("Warning: 'your_financial_data.csv' not found. Using dummy data for model generation.")
    # Create dummy data if the file doesn't exist
    

# --- Define Features and Targets ---
profile_features = ['Income', 'Age', 'Dependents', 'Occupation', 'City_Tier', 'Rent', 'Loan_Repayment', 'Insurance']
expense_categories = ['Groceries', 'Transport', 'Eating_Out'] # Add more expense columns from your data here

# --- Define Preprocessing ---
categorical_features = ['Occupation', 'City_Tier']
numerical_features = [f for f in profile_features if f not in categorical_features]

preprocessor = ColumnTransformer(
    transformers=[
        ('num', 'passthrough', numerical_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
    ])

# --- Train and Save a Model for Each Category ---
for category in expense_categories:
    print(f"Training model for '{category}'...")
    
    X = df[profile_features]
    y = df[category]
    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42)

    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', RandomForestRegressor(n_estimators=100, random_state=42))
    ])
    pipeline.fit(X_train, y_train)
    
    # Save the trained model
    filename = f'model_budget_{category}.pkl'
    joblib.dump(pipeline, filename)
    print(f"  -> Model saved as '{filename}'")

print("\n--- Budget Prediction Model Training Complete ---")