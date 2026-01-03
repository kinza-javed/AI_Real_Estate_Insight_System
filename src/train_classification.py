import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import joblib
from pathlib import Path
import json

# Load features
df = pd.read_csv("data/final_features.csv")

X = df.drop(columns=["price", "affordable"])
y = df["affordable"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Baseline logistic regression
log = LogisticRegression(max_iter=1000)
log.fit(X_train, y_train)
y_pred_log = log.predict(X_test)

log_metrics = {
    'accuracy': float(accuracy_score(y_test, y_pred_log))
}
print('Logistic accuracy:', log_metrics['accuracy'])

# Random Forest classifier
rf = RandomForestClassifier(n_estimators=200, random_state=42)
rf.fit(X_train, y_train)
y_pred = rf.predict(X_test)

metrics = {
    'accuracy': float(accuracy_score(y_test, y_pred))
}
print('RF accuracy:', metrics['accuracy'])
print('Confusion Matrix:\n', confusion_matrix(y_test, y_pred))

models_dir = Path('models')
models_dir.mkdir(parents=True, exist_ok=True)
joblib.dump(log, models_dir / 'logistic_model.pkl')
joblib.dump(rf, models_dir / 'rf_classifier.pkl')

# Save metrics
with open(models_dir / 'classification_metrics.json', 'w') as f:
    json.dump({'logistic': log_metrics, 'random_forest': metrics}, f, indent=2)

print('Classification models and metrics saved.')
