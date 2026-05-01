import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score

from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from imblearn.over_sampling import SMOTE
import pickle

df = pd.read_csv("creditcard.csv")

print(df.shape)
df.head()

print(df['Class'].value_counts())

X = df.drop("Class", axis=1)
y = df["Class"]

non_nan_indices = y.dropna().index
X_filtered = X.loc[non_nan_indices]
y_filtered = y.loc[non_nan_indices]

X_train, X_test, y_train, y_test = train_test_split(
    X_filtered, y_filtered, test_size=0.2, random_state=42, stratify=y_filtered
)

smote = SMOTE(random_state=42)

X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

print(y_train_res.value_counts())

scaler = StandardScaler()

X_train_res = scaler.fit_transform(X_train_res)
X_test = scaler.transform(X_test)

xgb = XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1)
xgb.fit(X_train_res, y_train_res)

y_pred = xgb.predict(X_test)

print(classification_report(y_test, y_pred))

roc = roc_auc_score(y_test, xgb.predict_proba(X_test)[:,1])
print("ROC-AUC:", roc)



with open("model.pkl", "wb") as f:
    pickle.dump(xgb, f)
    
pickle.dump(scaler, open("scaler.pkl", "wb"))