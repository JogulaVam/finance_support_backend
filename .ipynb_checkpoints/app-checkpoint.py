from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import pandas as pd
import os
import glob

app = Flask(__name__)
CORS(app) # Allow requests from the React frontend

# --- Global dictionary to hold all loaded models ---
MODELS = {
    "budgeting": {},
    "recommendations": {},
    "health_score": None,
    "score_mapping": None
}

def load_models():
    """Load all .pkl files from the directory into the global MODELS dict."""
    global MODELS
    try:
        # Load budgeting models
        for f in glob.glob("model_budget_*.pkl"):
            category = f.replace("model_budget_", "").replace(".pkl", "")
            MODELS["budgeting"][category] = joblib.load(f)
        print(f"Loaded {len(MODELS['budgeting'])} budgeting models.")

        # Load recommendation models
        for f in glob.glob("model_recommendation_*.pkl"):
            category = f.replace("model_recommendation_", "").replace(".pkl", "")
            MODELS["recommendations"][category] = joblib.load(f)
        print(f"Loaded {len(MODELS['recommendations'])} recommendation models.")
        
        # Load health score model and mapping
        MODELS["health_score"] = joblib.load("model_financial_health_score.pkl")
        MODELS["score_mapping"] = joblib.load("score_mapping.pkl")
        print("Loaded health score model and mapping.")
        
        print("\n--- All models loaded successfully! API is ready. ---")
        
    except FileNotFoundError as e:
        print(f"FATAL ERROR: A model file was not found: {e}")
        print("Please run the training scripts (1, 2, 3) to generate all .pkl files first.")
        MODELS = {} # Reset to indicate failure

# --- API Endpoint for Predictive Budgeting ---
@app.route('/predict_budget', methods=['POST'])
def predict_budget():
    if not MODELS or not MODELS["budgeting"]:
        return jsonify({"error": "Budgeting models are not loaded"}), 500

    data = request.json
    user_profile = pd.DataFrame([data])
    
    predictions = {}
    for category, model in MODELS["budgeting"].items():
        prediction = model.predict(user_profile)[0]
        predictions[category] = round(prediction, 2)
            
    return jsonify(predictions)

# --- API Endpoint for Recommendations ---
@app.route('/recommend', methods=['POST'])
def get_recommendations():
    if not MODELS or not MODELS["recommendations"]:
        return jsonify({"error": "Recommendation models are not loaded"}), 500

    data = request.json
    user_profile = pd.DataFrame([data])
    
    recommendations = {}
    for category, model in MODELS["recommendations"].items():
        # The target column name (e.g., 'Potential_Savings_Groceries') is needed for the model
        display_name = category.replace('Potential_Savings_', '').replace('_', ' ').title()
        prediction = model.predict(user_profile)[0]
        if prediction > 20: # Only recommend if savings are somewhat significant
            recommendations[display_name] = round(prediction, 2)
            
    return jsonify(recommendations)

# --- API Endpoint for Financial Health Score ---
@app.route('/score', methods=['POST'])
def get_health_score():
    if not MODELS or not MODELS["health_score"]:
        return jsonify({"error": "Health score model is not loaded"}), 500

    data = request.json
    user_profile = pd.DataFrame([data])
    
    # Engineer the features the model was trained on
    user_profile['Debt_to_Income_Ratio'] = user_profile['Loan_Repayment'] / (user_profile['Income'] + 1e-6)
    user_profile['Savings_Rate'] = user_profile['Desired_Savings'] / (user_profile['Income'] + 1e-6)

    cluster = MODELS["health_score"].predict(user_profile)[0]
    score = MODELS["score_mapping"].get(cluster, 0)
    
    return jsonify({"score": score})

if __name__ == '__main__':
    load_models()
    app.run(debug=True, port=5000)