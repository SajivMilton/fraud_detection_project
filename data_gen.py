"""data_gen.py
Generates a synthetic transactions CSV for demo and testing.
Usage: python data_gen.py
"""
import pandas as pd
import numpy as np
import os
rng = np.random.default_rng(42)
n = 20000
user_ids = rng.integers(1, 5000, size=n)
amounts = np.round(np.exp(rng.normal(4, 1, size=n)),2)  # skewed amounts
hours = rng.integers(0,24,size=n)
merchant_id = rng.integers(1,1000,size=n)
is_international = rng.choice([0,1], size=n, p=[0.98,0.02])
device_type = rng.choice(['android','ios','web'], size=n, p=[0.6,0.3,0.1])
# create label with a small fraud probability that depends on amount, international and odd hours
prob = 0.001 + (amounts>200)*0.005 + (is_international==1)*0.02 + ((hours<6)|(hours>23))*0.003
labels = (rng.random(n) < prob).astype(int)
df = pd.DataFrame({
    'transaction_id': ['T'+str(i) for i in range(1,n+1)],
    'user_id': user_ids,
    'merchant_id': merchant_id,
    'amount': amounts,
    'hour': hours,
    'is_international': is_international,
    'device_type': device_type,
    'label_fraud': labels
})
os.makedirs('data', exist_ok=True)
df.to_csv(os.path.join('data','synthetic_transactions.csv'), index=False)
print('Wrote data/synthetic_transactions.csv, shape:', df.shape)
