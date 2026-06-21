"""
Fraud Detection Model Training
Trains: Logistic Regression, Decision Tree, Random Forest, XGBoost, Isolation Forest
"""
import pandas as pd
import numpy as np
import os
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
    f1_score, roc_auc_score, confusion_matrix, classification_report, roc_curve)
from imblearn.over_sampling import SMOTE

import warnings
warnings.filterwarnings('ignore')

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print("XGBoost not installed, skipping.")

# Load data
print("Loading data...")
if not os.path.exists('data/fraud_dataset.csv'):
    print("Dataset not found, generating...")
    from generate_data import generate_transactions
    os.makedirs('data', exist_ok=True)
    df = generate_transactions()
    df.to_csv('data/fraud_dataset.csv', index=False)
else:
    df = pd.read_csv('data/fraud_dataset.csv')

print(f"Dataset shape: {df.shape}, Fraud rate: {df['is_fraud'].mean():.2%}")

# Feature Engineering
df['is_night'] = df['transaction_hour'].apply(lambda x: 1 if x <= 5 or x >= 22 else 0)
df['amount_to_balance_ratio'] = df['amount'] / (df['account_balance'] + 1)
df['high_velocity'] = (df['transactions_last_24h'] > 3).astype(int)
df['is_high_amount'] = (df['amount'] > df['amount'].quantile(0.95)).astype(int)

# Encode categoricals
cat_cols = ['payment_method', 'transaction_type', 'customer_location', 'device_type']
encoders = {}
for col in cat_cols:
    le = LabelEncoder()
    df[col + '_enc'] = le.fit_transform(df[col])
    encoders[col] = le

# Features
features = [
    'amount', 'customer_age', 'account_balance', 'transaction_hour',
    'prev_transaction_count', 'is_international', 'transactions_last_24h',
    'is_night', 'amount_to_balance_ratio', 'high_velocity', 'is_high_amount',
    'payment_method_enc', 'transaction_type_enc', 'customer_location_enc', 'device_type_enc'
]

X = df[features]
y = df['is_fraud']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

# Scale
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Handle imbalance with SMOTE (for supervised models)
smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train_scaled, y_train)
print(f"After SMOTE: {np.bincount(y_train_res)}")

# Models
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42),
    'Decision Tree': DecisionTreeClassifier(max_depth=8, class_weight='balanced', random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=150, max_depth=12, class_weight='balanced', random_state=42, n_jobs=-1),
}
if HAS_XGB:
    models['XGBoost'] = XGBClassifier(
        n_estimators=150, max_depth=6, learning_rate=0.1,
        subsample=0.8, colsample_bytree=0.8,
        scale_pos_weight=len(y_train[y_train==0])/len(y_train[y_train==1]),
        eval_metric='logloss', random_state=42, n_jobs=-1
    )

results = []
os.makedirs('results', exist_ok=True)
os.makedirs('models', exist_ok=True)

plt.figure(figsize=(8,6))
for name, model in models.items():
    print(f"\nTraining {name}...")
    model.fit(X_train_res, y_train_res)
    y_pred = model.predict(X_test_scaled)
    y_proba = model.predict_proba(X_test_scaled)[:,1] if hasattr(model, "predict_proba") else y_pred
    
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc = roc_auc_score(y_test, y_proba)
    
    results.append([name, acc, prec, rec, f1, roc])
    print(f"{name} -> Acc: {acc:.4f}, Prec: {prec:.3f}, Rec: {rec:.3f}, F1: {f1:.3f}, ROC-AUC: {roc:.3f}")
    
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    plt.plot(fpr, tpr, label=f"{name} (AUC={roc:.3f})")

# Isolation Forest - anomaly detection
print("\nTraining Isolation Forest...")
iso = IsolationForest(n_estimators=200, contamination=0.021, random_state=42)
iso.fit(X_train_scaled)
iso_pred = iso.predict(X_test_scaled)
iso_pred = np.where(iso_pred == -1, 1, 0)  # -1 = anomaly = fraud
iso_score = -iso.decision_function(X_test_scaled)

acc = accuracy_score(y_test, iso_pred)
prec = precision_score(y_test, iso_pred)
rec = recall_score(y_test, iso_pred)
f1 = f1_score(y_test, iso_pred)
roc = roc_auc_score(y_test, iso_score)
results.append(['Isolation Forest', acc, prec, rec, f1, roc])
print(f"Isolation Forest -> Acc: {acc:.4f}, Prec: {prec:.3f}, Rec: {rec:.3f}, F1: {f1:.3f}, ROC-AUC: {roc:.3f}")

fpr, tpr, _ = roc_curve(y_test, iso_score)
plt.plot(fpr, tpr, label=f"Isolation Forest (AUC={roc:.3f})", linestyle='--')

plt.plot([0,1],[0,1],'k--', alpha=0.3)
plt.xlabel('False Positive Rate'); plt.ylabel('True Positive Rate')
plt.title('ROC Curves - Fraud Detection Models')
plt.legend()
plt.tight_layout()
plt.savefig('results/roc_curves.png', dpi=120)
plt.close()

# Results table
results_df = pd.DataFrame(results, columns=['Model','Accuracy','Precision','Recall','F1','ROC-AUC'])
print("\n=== MODEL COMPARISON ===")
print(results_df.sort_values('F1', ascending=False).to_string(index=False))
results_df.to_csv('results/model_comparison.csv', index=False)

# Pick best model (highest F1, supervised)
supervised_results = results_df[results_df['Model'] != 'Isolation Forest']
best_name = supervised_results.sort_values('F1', ascending=False).iloc[0]['Model']
best_model = models[best_name]
print(f"\nBest model: {best_name}")

# Confusion matrix
y_pred_best = best_model.predict(X_test_scaled)
cm = confusion_matrix(y_test, y_pred_best)
plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Legit','Fraud'], yticklabels=['Legit','Fraud'])
plt.xlabel('Predicted'); plt.ylabel('Actual')
plt.title(f'Confusion Matrix - {best_name}')
plt.tight_layout()
plt.savefig('results/confusion_matrix.png', dpi=120)
plt.close()

# Feature importance
if hasattr(best_model, 'feature_importances_'):
    imp = pd.Series(best_model.feature_importances_, index=features).sort_values(ascending=True)
    plt.figure(figsize=(8,5))
    imp.tail(12).plot(kind='barh')
    plt.title(f'Feature Importance - {best_name}')
    plt.tight_layout()
    plt.savefig('results/feature_importance.png', dpi=120)
    plt.close()

# Save pipeline
joblib.dump({
    'model': best_model,
    'scaler': scaler,
    'encoders': encoders,
    'features': features,
    'model_name': best_name
}, 'models/fraud_model.pkl')

print("\nSaved models/fraud_model.pkl")
print("Plots saved in results/")
print("Done.")
