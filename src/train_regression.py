import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
from pathlib import Path
import numpy as np
import json

# Load features
df = pd.read_csv("data/final_features.csv")
feature_cols = [c for c in df.columns if c not in ['price','affordable']]
X = df[feature_cols]
y = df['price']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Baseline linear model
linear = LinearRegression()
linear.fit(X_train, y_train)

y_pred_lin = linear.predict(X_test)

lin_metrics = {
    'mae': float(mean_absolute_error(y_test, y_pred_lin)),
    'rmse': float(np.sqrt(mean_squared_error(y_test, y_pred_lin))),
    'r2': float(r2_score(y_test, y_pred_lin))
}
print('Linear MAE:', lin_metrics['mae'], 'RMSE:', lin_metrics['rmse'], 'R2:', lin_metrics['r2'])

# Gradient Boosting (stronger)
gbr = GradientBoostingRegressor(n_estimators=200, max_depth=6, random_state=42)
gbr.fit(X_train, y_train)

y_pred = gbr.predict(X_test)

metrics = {
    'mae': float(mean_absolute_error(y_test, y_pred)),
    'rmse': float(np.sqrt(mean_squared_error(y_test, y_pred))),
    'r2': float(r2_score(y_test, y_pred))
}
print('GBR MAE:', metrics['mae'], 'RMSE:', metrics['rmse'], 'R2:', metrics['r2'])

# Save models and metrics
models_dir = Path('models')
models_dir.mkdir(parents=True, exist_ok=True)
joblib.dump(linear, models_dir / 'linear_model.pkl')
joblib.dump(gbr, models_dir / 'gbr_regressor.pkl')

# Feature importances
importances = dict(zip(feature_cols, map(float, gbr.feature_importances_)))

with open(models_dir / 'regression_metrics.json', 'w') as f:
    json.dump({'linear': lin_metrics, 'gbr': metrics, 'importances': importances}, f, indent=2)

print('Models and metrics saved to models/')
