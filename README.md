# Real Estate Price & Affordability Predictor 🏠

**Short summary:** A full end-to-end real estate ML pipeline that ingests the provided `Data/Property.csv`, preprocesses and engineers features, trains regression and classification models (price prediction and affordability), and serves an interactive Streamlit UI for inference and analysis.

---

## 🔍 Features

- Data ingestion & robust preprocessing (area unit parsing, date/year handling, geospatial distance to city centroid)
- Feature engineering with encoders and scaler (saved to `models/`)
- Regression models (Linear baseline + GradientBoostingRegressor production)
- Classification models (Logistic baseline + RandomForest production) for affordability label
- Streamlit frontend (`ui/app.py`) with polished UI, KPI cards, charts, and prediction form
- Command-line scripts for each pipeline step so you can reproduce training locally

---

## 📁 Project structure

```
README.md
requirements.txt
Data/                # raw datasets (Property.csv, zameen.csv)
data/                # generated cleaned CSVs and feature tables
model/               # (optional) extra model code
notebooks/           # exploratory notebooks
src/
  ├─ data_preprocessing.py
  ├─ feature_engineering.py
  ├─ train_regression.py
  └─ train_classification.py
ui/
  └─ app.py         # Streamlit app
models/              # saved artifacts: scaler, encoders, models, metrics
```

---

## ⚙️ Requirements

All development was done using Python 3.10–3.13 and the packages in `requirements.txt`.

Typical packages used:
- pandas, numpy
- scikit-learn, joblib
- streamlit, altair
- matplotlib, seaborn

---

## 🔧 Setup (Windows example)

1. Create & activate virtual environment (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
python -m pip install -r requirements.txt
```

(If using CMD, activate with `.venv\Scripts\activate.bat`.)

2. Verify dependencies installed:

```powershell
python -c "import pandas, sklearn, streamlit; print('OK')"
```

---

## 🧹 Data & Preprocessing

- The primary dataset used is `Data/Property.csv` (the richer dataset). The preprocessing script `src/data_preprocessing.py`:
  - reads `Property.csv`, normalizes column names
  - parses `area` values (Kanal, Marla, sqft) into a single `area_sqft`
  - cleans numeric values and dates and computes `age` and `dist_to_center_km`
  - computes `price_per_sqft` and filters obvious outliers
  - writes `data/cleaned_property.csv`

Run:

```powershell
python src/data_preprocessing.py
```

---

## 🛠 Feature engineering

Run feature engineering to produce the final feature set and save encoders & scaler:

```powershell
python src/feature_engineering.py
```

Outputs:
- `data/final_features.csv` (training features)
- `models/scaler.pkl` and `models/*_encoder.pkl`

---

## 🔢 Train models

Regression (price prediction):

```powershell
python src/train_regression.py
```

Classification (affordability):

```powershell
python src/train_classification.py
```

Models and metrics are saved in `models/` (e.g. `gbr_regressor.pkl`, `rf_classifier.pkl`, and JSON metric files).

---

## 🖥 Run the Streamlit UI

Start the web UI (default port 8501). If port is busy, pass `--server.port`.

```powershell
# default
python -m streamlit run ui/app.py
# or choose port
python -m streamlit run ui/app.py --server.port 8505
```

Open in your browser: http://localhost:8501 (or the port you used).

UI tips:
- The app loads `models/` artifacts automatically for predictions.
- To change the color scheme, update the CSS section near the top of `ui/app.py` (we added a teal palette option you can tweak).

---

## ✅ Quick commands summary

- Install: `python -m pip install -r requirements.txt`
- Preprocess: `python src/data_preprocessing.py`
- Feature engineering: `python src/feature_engineering.py`
- Train regressors: `python src/train_regression.py`
- Train classifiers: `python src/train_classification.py`
- Run UI: `python -m streamlit run ui/app.py --server.port 8501`

---

## 🐞 Troubleshooting

- Port already in use: use `--server.port 8502` or kill the existing process.
- Missing package error: ensure virtualenv is activated and `pip install -r requirements.txt` ran successfully.
- Streamlit `st.form` errors: the app avoids using `st.button` inside a `st.form` to comply with Streamlit's rules; use dropdowns/radios instead.
- Model scaler/feature warnings: always pass a DataFrame with the same column names and order used during training.

---

## 📦 Packaging & Deployment ideas

- Create a Dockerfile that installs Python, copies the repo, installs `requirements.txt`, runs preprocessing and training (or only starts the Streamlit app for inference).
- For production, add authentication, logging, and model monitoring.

---

## 🤝 Contribution

Contributions, bug reports and PRs are welcome — please open an issue describing the change and test locally.

---

## 📄 License & Contact

This project is provided for educational purposes. Add your preferred license here.

If you want more help (theme switcher, deploy with Docker, add retrain button in UI), tell me which item to prioritize and I’ll implement it next.
