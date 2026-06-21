from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np
import pandas as pd
import os

app = Flask(__name__)

MODEL_PATH = 'models/fraud_model.pkl'
if not os.path.exists(MODEL_PATH):
    print("Model not found. Please run python train.py first.")
    model_bundle = None
else:
    model_bundle = joblib.load(MODEL_PATH)

payment_methods = ['Credit Card', 'Debit Card', 'UPI', 'Net Banking', 'Wallet']
transaction_types = ['Online Purchase', 'Bill Payment', 'Transfer', 'Recharge', 'Subscription']
locations = ['Mumbai', 'Delhi', 'Bangalore', 'Hyderabad', 'Chennai', 'Kolkata', 'Pune', 'Ahmedabad']
devices = ['Mobile', 'Desktop', 'Tablet']

@app.route('/')
def index():
    return render_template('index.html',
        payment_methods=payment_methods,
        transaction_types=transaction_types,
        locations=locations,
        devices=devices,
        model_name=model_bundle['model_name'] if model_bundle else 'Not trained'
    )

@app.route('/predict', methods=['POST'])
def predict():
    if model_bundle is None:
        return jsonify({'error': 'Model not trained'}), 500
    
    data = request.form if request.form else request.json
    
    def getf(k, default=0, cast=float):
        v = data.get(k, default)
        try: return cast(v)
        except: return default
    
    amount = getf('amount', 1000)
    payment_method = data.get('payment_method', 'UPI')
    transaction_type = data.get('transaction_type', 'Online Purchase')
    customer_age = getf('customer_age', 30, int)
    customer_location = data.get('customer_location', 'Mumbai')
    device_type = data.get('device_type', 'Mobile')
    account_balance = getf('account_balance', 50000)
    transaction_hour = getf('transaction_hour', 14, int)
    prev_transaction_count = getf('prev_transaction_count', 10, int)
    is_international = getf('is_international', 0, int)
    transactions_last_24h = getf('transactions_last_24h', 1, int)
    
    # Feature engineering (must match train.py)
    is_night = 1 if transaction_hour <= 5 or transaction_hour >= 22 else 0
    amount_to_balance_ratio = amount / (account_balance + 1)
    high_velocity = 1 if transactions_last_24h > 3 else 0
    # high amount threshold approx 9500 from training data 95th percentile
    is_high_amount = 1 if amount > 9500 else 0
    
    encoders = model_bundle['encoders']
    def safe_encode(col, val, default_list):
        le = encoders[col]
        if val in le.classes_:
            return int(le.transform([val])[0])
        return 0
    
    features_dict = {
        'amount': amount,
        'customer_age': customer_age,
        'account_balance': account_balance,
        'transaction_hour': transaction_hour,
        'prev_transaction_count': prev_transaction_count,
        'is_international': is_international,
        'transactions_last_24h': transactions_last_24h,
        'is_night': is_night,
        'amount_to_balance_ratio': amount_to_balance_ratio,
        'high_velocity': high_velocity,
        'is_high_amount': is_high_amount,
        'payment_method_enc': safe_encode('payment_method', payment_method, payment_methods),
        'transaction_type_enc': safe_encode('transaction_type', transaction_type, transaction_types),
        'customer_location_enc': safe_encode('customer_location', customer_location, locations),
        'device_type_enc': safe_encode('device_type', device_type, devices),
    }
    
    X = pd.DataFrame([features_dict])[model_bundle['features']]
    X_scaled = model_bundle['scaler'].transform(X)
    
    model = model_bundle['model']
    pred = model.predict(X_scaled)[0]
    proba = model.predict_proba(X_scaled)[0,1] if hasattr(model, 'predict_proba') else float(pred)
    
    risk_score = round(proba * 100, 1)
    
    if pred == 1:
        label = "Fraudulent Transaction 🚨"
        status = "fraud"
    else:
        label = "Legitimate Transaction ✅"
        status = "legit"
    
    result = {
        'prediction': label,
        'status': status,
        'fraud_probability': risk_score,
        'model': model_bundle['model_name']
    }
    
    if request.is_json or request.headers.get('Accept') == 'application/json':
        return jsonify(result)
    
    return render_template('index.html',
        payment_methods=payment_methods,
        transaction_types=transaction_types,
        locations=locations,
        devices=devices,
        model_name=model_bundle['model_name'],
        result=result,
        form_data=data
    )

if __name__ == '__main__':
    app.run(debug=True)
