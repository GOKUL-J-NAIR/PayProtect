"""
Fraud Detection for Online Payments - Synthetic Data Generator
Generates realistic transaction data with fraud patterns
"""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os

np.random.seed(42)

N_SAMPLES = 20000
FRAUD_RATE = 0.021

def generate_transactions(n=N_SAMPLES):
    data = []
    
    payment_methods = ['Credit Card', 'Debit Card', 'UPI', 'Net Banking', 'Wallet']
    transaction_types = ['Online Purchase', 'Bill Payment', 'Transfer', 'Recharge', 'Subscription']
    locations = ['Mumbai', 'Delhi', 'Bangalore', 'Hyderabad', 'Chennai', 'Kolkata', 'Pune', 'Ahmedabad']
    devices = ['Mobile', 'Desktop', 'Tablet']
    
    for i in range(n):
        is_fraud = np.random.rand() < FRAUD_RATE
        
        age = np.random.randint(18, 70)
        account_balance = np.random.lognormal(10.5, 0.8)
        
        if is_fraud:
            # Fraud patterns
            amount = np.random.lognormal(8.5, 1.2)  # Higher amounts
            hour = np.random.choice([0,1,2,3,4,22,23], p=[0.15,0.15,0.15,0.15,0.15,0.15,0.10])
            is_international = np.random.choice([0,1], p=[0.4,0.6])
            prev_count = np.random.randint(0, 5)
            device = np.random.choice(devices, p=[0.7, 0.2, 0.1])
            payment_method = np.random.choice(payment_methods, p=[0.45, 0.2, 0.15, 0.1, 0.1])
        else:
            amount = np.random.lognormal(6.5, 1.0)
            hour = int(np.clip(np.random.normal(14, 5), 0, 23))
            is_international = np.random.choice([0,1], p=[0.93,0.07])
            prev_count = np.random.randint(1, 40)
            device = np.random.choice(devices, p=[0.55, 0.35, 0.1])
            payment_method = np.random.choice(payment_methods, p=[0.3, 0.3, 0.2, 0.1, 0.1])
        
        amount = np.clip(amount, 10, 250000)
        if amount > account_balance * 0.9 and is_fraud:
            pass  # fraud often exceeds balance patterns
        account_balance = max(account_balance, amount * np.random.uniform(1.2, 8.0))
        
        transaction_type = np.random.choice(transaction_types)
        location = np.random.choice(locations)
        
        # Velocity feature
        transactions_last_24h = prev_count // 7 + np.random.poisson(2 if is_fraud else 0.8)
        
        data.append({
            'transaction_id': f'TXN{i+100000}',
            'amount': round(amount, 2),
            'payment_method': payment_method,
            'transaction_type': transaction_type,
            'customer_age': age,
            'customer_location': location,
            'device_type': device,
            'account_balance': round(account_balance, 2),
            'transaction_hour': hour,
            'prev_transaction_count': prev_count,
            'is_international': is_international,
            'transactions_last_24h': transactions_last_24h,
            'is_fraud': int(is_fraud)
        })
    
    df = pd.DataFrame(data)
    return df

if __name__ == '__main__':
    os.makedirs('data', exist_ok=True)
    df = generate_transactions()
    df.to_csv('data/fraud_dataset.csv', index=False)
    print(f"Generated {len(df)} transactions")
    print(f"Fraud rate: {df['is_fraud'].mean():.2%}")
    print(df.head())
    print("\nSaved to data/fraud_dataset.csv")
