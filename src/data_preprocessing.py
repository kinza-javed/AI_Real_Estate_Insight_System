import sys
from pathlib import Path
import re
import math

try:
    import pandas as pd
    import numpy as np
except ImportError:
    print("Missing dependency: pandas or numpy. Please run: pip install -r requirements.txt")
    sys.exit(1)

# Constants for area conversion (Pakistan)
SQFT_PER_MARLA = 272.25
MARLA_PER_KANAL = 20
SQFT_PER_KANAL = SQFT_PER_MARLA * MARLA_PER_KANAL

# Haversine distance
def haversine(lat1, lon1, lat2, lon2):
    R = 6371.0  # km
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi/2)**2 + math.cos(phi1)*math.cos(phi2)*math.sin(dlambda/2)**2
    return 2 * R * math.asin(math.sqrt(a))

# Parse area strings to sqft
def _clean_number_str(num_str: str):
    # remove commas and spaces, keep dots
    return num_str.replace(',','').replace(' ', '')

def parse_area_to_sqft(val):
    if pd.isna(val):
        return np.nan
    if isinstance(val, (int, float)):
        return float(val)
    s = str(val).lower().strip()
    # common numeric
    s_num_match = re.search(r"(\d+[\.,]?\d*)", s)
    s_num = None
    if s_num_match:
        s_num = _clean_number_str(s_num_match.group(1))
    if 'kanal' in s:
        num = float(s_num) if s_num else 1.0
        return num * SQFT_PER_KANAL
    if 'marla' in s:
        num = float(s_num) if s_num else 1.0
        return num * SQFT_PER_MARLA
    # handle patterns like '6 kanal 3 marla'
    m_kanal = re.search(r"(\d+[\.,]?\d*)\s*kanal", s)
    m_marla = re.search(r"(\d+[\.,]?\d*)\s*marla", s)
    if m_kanal or m_marla:
        total = 0.0
        if m_kanal:
            total += float(_clean_number_str(m_kanal.group(1))) * SQFT_PER_KANAL
        if m_marla:
            total += float(_clean_number_str(m_marla.group(1))) * SQFT_PER_MARLA
        if total > 0:
            return total
    # sqft explicit
    if 'sqft' in s or 'sq ft' in s or 'sq.ft' in s:
        num = float(s_num) if s_num else np.nan
        return num
    # last resort: extract first number
    if s_num:
        return float(s_num)
    return np.nan

# Resolve repo and data paths
repo_root = Path(__file__).resolve().parents[1]
prop_path = repo_root / 'Data' / 'Property.csv'
if not prop_path.exists():
    print("Could not find 'Property.csv' in 'Data/' directory.")
    sys.exit(1)

print(f"Loading data from: {prop_path}")
# Property.csv uses semicolon separators and quoted fields
try:
    df = pd.read_csv(prop_path, sep=';', quotechar='"', encoding='utf-8', engine='python')
except Exception as e:
    print("Failed to read Property.csv:", e)
    sys.exit(1)

print("Original Shape:", df.shape)

# Standardize columns
df.columns = [c.strip().lower() for c in df.columns]

# Rename fields for consistency
if 'baths' in df.columns and 'bathrooms' not in df.columns:
    df.rename(columns={'baths':'bathrooms'}, inplace=True)
if 'size' in df.columns and 'area' not in df.columns:
    df.rename(columns={'size':'area'}, inplace=True)

# Parse area into sqft
df['area_sqft'] = df['area'].apply(parse_area_to_sqft)

# Convert numeric fields
df['price'] = pd.to_numeric(df['price'], errors='coerce')
for c in ['bedrooms', 'bathrooms']:
    if c in df.columns:
        df[c] = pd.to_numeric(df[c], errors='coerce')

# Parse dates and compute approximate age relative to dataset max year
if 'date_added' in df.columns:
    df['date_added'] = pd.to_datetime(df['date_added'], errors='coerce')
    max_year = df['date_added'].dt.year.max()
    df['listing_year'] = df['date_added'].dt.year
    df['age'] = max_year - df['listing_year']
else:
    df['age'] = np.nan

# Compute city centroids and distance to centroid (km)
if 'latitude' in df.columns and 'longitude' in df.columns:
    df['latitude'] = pd.to_numeric(df['latitude'], errors='coerce')
    df['longitude'] = pd.to_numeric(df['longitude'], errors='coerce')
    centroids = df.groupby('city')[['latitude','longitude']].mean().rename(columns={'latitude':'city_lat','longitude':'city_lon'})
    df = df.merge(centroids, on='city', how='left')
    df['dist_to_center_km'] = df.apply(lambda r: haversine(r['latitude'], r['longitude'], r['city_lat'], r['city_lon']) if pd.notna(r['latitude']) and pd.notna(r['longitude']) and pd.notna(r['city_lat']) else np.nan, axis=1)
else:
    df['dist_to_center_km'] = np.nan

# Keep only useful columns
keep_cols = ['property_id','city','location','property_type','purpose','price','area_sqft','bedrooms','bathrooms','latitude','longitude','age','dist_to_center_km']
existing_keep = [c for c in keep_cols if c in df.columns]
clean_df = df[existing_keep].copy()

# Drop rows with no essential numeric data
before = clean_df.shape[0]
clean_df = clean_df.dropna(subset=['price','area_sqft'])
clean_df = clean_df[(clean_df['price']>0) & (clean_df['area_sqft']>0)]
after = clean_df.shape[0]

# Remove extreme outliers in price per sqft
clean_df['price_per_sqft'] = clean_df['price'] / clean_df['area_sqft']
ppsq_cap = clean_df['price_per_sqft'].quantile(0.999)
clean_df = clean_df[clean_df['price_per_sqft'] <= ppsq_cap]

print(f"Rows: original={before}, after_dropna_and_filter={after}, final={clean_df.shape[0]}")

# Save cleaned dataset
out_dir = repo_root / 'data'
out_dir.mkdir(parents=True, exist_ok=True)
out_file = out_dir / 'cleaned_property.csv'
clean_df.to_csv(out_file, index=False)
