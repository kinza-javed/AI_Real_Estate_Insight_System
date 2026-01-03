import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from pathlib import Path
import pandas as pd
import numpy as np
import joblib

# Resolve paths
repo_root = Path(__file__).resolve().parents[1]
clean_path = repo_root / "data" / "cleaned_property.csv"
if not clean_path.exists():
    raise FileNotFoundError(f"Expected cleaned file at {clean_path}")

print("Loaded cleaned data:", clean_path)
df = pd.read_csv(clean_path)

# Ensure numeric defaults
for c in ['bedrooms','bathrooms','age','dist_to_center_km']:
    if c not in df.columns:
        df[c] = np.nan

# Fill missing bedrooms/bathrooms with median
for c in ['bedrooms','bathrooms']:
    df[c] = df[c].fillna(df[c].median())

# Price per square foot
df['price_per_sqft'] = df['price'] / df['area_sqft']

# Affordability label: below city median price
df['city_median_price'] = df.groupby('city')['price'].transform('median')
df['affordable'] = (df['price'] <= df['city_median_price']).astype(int)

# Encode categorical features
encoders = {}
for col in ['city','property_type','purpose']:
    if col in df.columns:
        le = LabelEncoder()
        df[f'{col}_enc'] = le.fit_transform(df[col].fillna('unknown'))
        encoders[col] = le

# Feature list
feature_cols = ['area_sqft','bedrooms','bathrooms','age','dist_to_center_km']
for e in ['city_enc','property_type_enc','purpose_enc']:
    if e in df.columns:
        feature_cols.append(e)

# Fill numeric NaNs with medians
for c in feature_cols:
    df[c] = df[c].fillna(df[c].median())

# Scale numeric features
scaler = StandardScaler()
df[feature_cols] = scaler.fit_transform(df[feature_cols])

# Final dataset
final_cols = feature_cols + ['price','affordable']
final_df = df[final_cols].copy()

# Save final features and artifacts
out_dir = repo_root / 'data'
out_dir.mkdir(parents=True, exist_ok=True)
final_file = out_dir / 'final_features.csv'
final_df.to_csv(final_file, index=False)

models_dir = repo_root / 'models'
models_dir.mkdir(parents=True, exist_ok=True)
joblib.dump(scaler, models_dir / 'scaler.pkl')
for k,enc in encoders.items():
    joblib.dump(enc, models_dir / f'{k}_encoder.pkl')

print('Feature engineering completed. Final dataset shape:', final_df.shape)
print('Saved final features to', final_file)
