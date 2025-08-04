import pandas as pd
import numpy as np
import os
import joblib
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

print("\n--- [Step 3/3] Starting Financial Health Score Model Training ---")
print(os.getcwd())

# --- Load Data ---
try:
    df = pd.read_csv('data.csv')
    print("Dataset 'your_financial_data.csv' loaded successfully.")
except FileNotFoundError:
    print("Warning: 'your_financial_data.csv' not found. Using dummy data.")

# --- Feature Engineering and Selection ---
df['Debt_to_Income_Ratio'] = df['Loan_Repayment'] / (df['Income'] + 1e-6)
df['Savings_Rate'] = df['Desired_Savings'] / (df['Income'] + 1e-6)

scoring_features = ['Income', 'Dependents', 'Disposable_Income', 'Debt_to_Income_Ratio', 'Savings_Rate', 'Occupation', 'City_Tier']
X_scoring = df[scoring_features]

# --- Define Preprocessing (Scaling is crucial here) ---
categorical_features = ['Occupation', 'City_Tier']
numerical_features = [f for f in scoring_features if f not in categorical_features]

preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numerical_features),
        ('cat', OneHotEncoder(), categorical_features)
    ])

# --- Train Clustering Model ---
OPTIMAL_K = 4 # Assuming 4 clusters is ideal
kmeans_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('clusterer', KMeans(n_clusters=OPTIMAL_K, random_state=42, n_init=10))
])
print(f"Training K-Means model with {OPTIMAL_K} clusters...")
kmeans_pipeline.fit(X_scoring)
df['Financial_Cluster'] = kmeans_pipeline.predict(X_scoring)

# --- Analyze Clusters and Create Score Mapping ---
cluster_analysis = df.groupby('Financial_Cluster')[['Income', 'Debt_to_Income_Ratio', 'Savings_Rate']].mean().sort_values(by='Income')
print("\nCluster Analysis Results (for creating the mapping):")
print(cluster_analysis)

# Create a mapping from cluster ID to score based on analysis.
# The cluster with high income, high savings rate, and low DTI gets the highest score.
score_mapping = {}
sorted_clusters = cluster_analysis.sort_values(by=['Savings_Rate', 'Income'], ascending=[False, False]).index
scores = [95, 80, 65, 50] # Assign best to worst scores
for i, cluster_id in enumerate(sorted_clusters):
    score_mapping[cluster_id] = scores[i]
print(f"\nGenerated Score Mapping: {score_mapping}")

# --- Save Model and Mapping ---
joblib.dump(kmeans_pipeline, 'model_financial_health_score.pkl')
joblib.dump(score_mapping, 'score_mapping.pkl')
print("\n  -> Model saved as 'model_financial_health_score.pkl'")
print("  -> Mapping saved as 'score_mapping.pkl'")

print("\n--- Financial Health Score Model Training Complete ---")