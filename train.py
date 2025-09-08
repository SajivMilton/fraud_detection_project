"""train.py
Simple training pipeline: loads synthetic data, does preprocessing, trains an XGBoost (if available)
or RandomForestClassifier, saves model as joblib.
Usage: python train.py
"""
import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
import joblib
try:
    import xgboost as xgb
    has_xgb = True
except Exception:
    has_xgb = False

df = pd.read_csv('data/synthetic_transactions.csv')
X = df.drop(columns=['transaction_id','label_fraud'])
y = df['label_fraud']

# basic feature engineering
X['amount_log'] = np.log1p(X['amount'])
X = X.drop(columns=['amount'])

numeric_feats = ['amount_log','hour','is_international']
cat_feats = ['device_type']

num_transform = make_pipeline(SimpleImputer(strategy='median'))
cat_transform = make_pipeline(SimpleImputer(strategy='constant', fill_value='missing'), OneHotEncoder(handle_unknown='ignore', sparse=False))
preproc = ColumnTransformer([('num', num_transform, numeric_feats),
                             ('cat', cat_transform, cat_feats)])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

if has_xgb:
    model = xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss', n_estimators=100, random_state=42)
else:
    model = RandomForestClassifier(n_estimators=200, class_weight='balanced', random_state=42, n_jobs=-1)

from sklearn.pipeline import Pipeline
pipe = Pipeline([('preproc', preproc), ('clf', model)])
pipe.fit(X_train, y_train)
print('Train score:', pipe.score(X_train, y_train))
print('Test score:', pipe.score(X_test, y_test))

os.makedirs('models', exist_ok=True)
joblib.dump(pipe, os.path.join('models','fraud_detector.joblib'))
print('Saved model to models/fraud_detector.joblib')
