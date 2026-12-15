import pandas as pd
import numpy as np
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

data = pd.read_csv(
    "dataset/spam.csv",
    encoding="latin-1"
)

print("Dataset loaded successfully!")
print("Dataset Shape:", data.shape)

data = data.drop(columns=["Email No."], errors="ignore")

X = data.drop(columns=["Prediction"])
y = data["Prediction"].astype(int)

X = X.fillna(0)

X = X.apply(pd.to_numeric, errors="coerce").fillna(0)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining data:", X_train.shape)
print("Testing data:", X_test.shape)

model = MultinomialNB()

print("\nTraining model...")

model.fit(X_train, y_train)

print("Training completed!")

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", accuracy * 100, "%")

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=["Not Spam", "Spam"]
    )
)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

os.makedirs("model", exist_ok=True)

joblib.dump(
    {
        "model": model,
        "features": X.columns.tolist()
    },
    "model/spam_model.pkl"
)

print("\nModel saved successfully!")
