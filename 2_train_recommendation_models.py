import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

print("\n--- [Step 2/3] Starting Recommendation Model Training ---")

# --- Load Data ---
try:
    df = pd.read_csv('data.csv')
    print("Dataset 'your_financial_data.csv' loaded successfully.")
except FileNotFoundError:
    print("Warning: 'your_financial_data.csv' not found. Using dummy data.")
    

# --- Find and Define Features and Targets ---
profile_features = ['Income', 'Age', 'Dependents', 'Occupation', 'City_Tier', 'Rent', 'Disposable_Income']
savings_categories = [col for col in df.columns if 'Potential_Savings_' in col]
print(f"Found savings categories to model: {savings_categories}")

# --- Define Preprocessing ---
categorical_features = ['Occupation', 'City_Tier']
numerical_features = [f for f in profile_features if f not in categorical_features]

preprocessor = ColumnTransformer(
    transformers=[
        ('num', 'passthrough', numerical_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
    ])

# --- Train and Save a Model for Each Category ---
for category in savings_categories:
    print(f"Training model for '{category}'...")
    
    X = df[profile_features]
    y = df[category]
    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42)

    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', RandomForestRegressor(n_estimators=100, random_state=42))
    ])
    pipeline.fit(X_train, y_train)
    
    filename = f'model_recommendation_{category}.pkl'
    joblib.dump(pipeline, filename)
    print(f"  -> Model saved as '{filename}'")

print("\n--- Recommendation Model Training Complete ---")