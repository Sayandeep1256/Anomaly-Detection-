

import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score


data = pd.read_csv("creditcard.csv")


X = data.drop("Class", axis=1)
y = data["Class"]


scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

model = IsolationForest(
    n_estimators=100,
    contamination=0.0017,
    random_state=42
)

model.fit(X_scaled)


predictions = model.predict(X_scaled)


predictions = np.where(predictions == -1, 1, 0)

# Evaluation
print("Accuracy:", accuracy_score(y, predictions))
print(classification_report(y, predictions))