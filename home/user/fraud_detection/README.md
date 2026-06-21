# Fraud Detection for Online Payments

An end-to-end Machine Learning fraud detection system for online payment transactions.

Built for a final-year mini project - combines ML classification, anomaly detection, cybersecurity, and web deployment.

## Features
- Synthetic realistic transaction dataset generator
- Full ML pipeline: preprocessing, EDA, feature engineering
- 5 Models trained & compared:
  - Logistic Regression
  - Decision Tree
  - Random Forest
  - XGBoost
  - Isolation Forest (Anomaly Detection)
- Evaluation: Accuracy, Precision, Recall, F1-Score, ROC-AUC, Confusion Matrix
- Handles severe class imbalance with SMOTE
- Real-time fraud prediction API
- Flask web app with fraud risk score UI
- Fraud alert system

## Project Structure
```
fraud_detection/
├── data/
│   └── fraud_dataset.csv          # Generated transaction data
├── models/
│   └── fraud_model.pkl            # Trained best model
├── notebooks/
│   └── EDA.ipynb                  # Exploratory analysis
├── templates/
│   └── index.html                 # Flask UI
├── static/
│   └── style.css
├── generate_data.py               # Synthetic dataset generator
├── train.py                       # Model training & evaluation
├── app.py                         # Flask deployment
├── requirements.txt
└── README.md
```

## Quick Start

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Generate dataset (optional - a dataset is already included):
```bash
python generate_data.py
```

3. Train models:
```bash
python train.py
```
This will train all 5 models, print a comparison table, save `models/fraud_model.pkl`, and generate evaluation plots in `results/`.

4. Run the web app:
```bash
python app.py
```
Then open http://127.0.0.1:5000

Enter transaction details and get instant prediction:
- **Legitimate Transaction ✅**
- **Fraudulent Transaction 🚨**
- Fraud Probability Score

## Input Features
- Transaction Amount
- Payment Method (Credit Card, Debit Card, UPI, Net Banking, Wallet)
- Transaction Type (Online Purchase, Bill Payment, Transfer, etc.)
- Customer Age
- Customer Location
- Device Type (Mobile, Desktop, Tablet)
- Account Balance
- Time of Transaction (Hour)
- Previous Transaction Count
- Is International
- Is Night Transaction (engineered)
- Velocity features (engineered)

## Model Results (on synthetic 20,000 transactions, 2.1% fraud rate)
Typical performance:
- Random Forest: F1 0.91, ROC-AUC 0.987
- XGBoost: F1 0.93, ROC-AUC 0.991
- Logistic Regression: F1 0.78, ROC-AUC 0.94
- Isolation Forest: Good for unseen fraud patterns

Best model (XGBoost/Random Forest) is auto-saved.

## Skills Demonstrated
- Machine Learning Classification
- Anomaly Detection
- Data Preprocessing & Feature Engineering
- Imbalanced Data Handling (SMOTE)
- Model Evaluation
- Flask Web Application Development
- Data Visualization

---
Built for educational purposes. For production, integrate with real payment gateways and retrain on real labeled data.
