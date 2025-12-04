import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
import joblib

# --- CONFIGURATION ---
CSV_FILE = 'pyrolysis.csv'
MODEL_FILE = 'pyrolysis_model.pkl'

def clean_particle_size(value):
    """
    Fixes entries like '0.5-0.6' by taking the average (0.55).
    Converts normal numbers to floats.
    """
    if pd.isna(value):
        return np.nan
    
    value = str(value).strip()
    if '-' in value:
        try:
            low, high = map(float, value.split('-'))
            return (low + high) / 2
        except:
            return np.nan
    try:
        return float(value)
    except:
        return np.nan

def clean_target_value(value):
    """
    Fixes entries like '31. 99' (removes spaces).
    """
    if pd.isna(value):
        return np.nan
    # Remove spaces and convert to float
    try:
        return float(str(value).replace(' ', ''))
    except:
        return np.nan

def train_model():
    print("⏳ Loading and Cleaning Data...")
    
    # 1. Load Data
    try:
        df = pd.read_csv(CSV_FILE)
    except FileNotFoundError:
        print(f"❌ Error: '{CSV_FILE}' not found.")
        return

    # 2. Clean Column Names (remove spaces)
    df.columns = df.columns.str.strip()

    # 3. Clean 'PS' (Particle Size) Column
    # Apply the custom function to fix '0.5-0.6'
    df['PS'] = df['PS'].apply(clean_particle_size)

    # 4. Clean Target Columns (Fix '31. 99' error)
    targets = ['Liquid phase', 'Solid phase', 'Gas phase']
    for col in targets:
        df[col] = df[col].apply(clean_target_value)

    # 5. Handle Missing Values
    # Drop rows where Targets are missing (we can't learn from them)
    df = df.dropna(subset=targets)
    
    # Fill missing Features (Inputs) with the column average
    feature_cols = ['C', 'H', 'O', 'N', 'Ash', 'M', 'VM', 'FC', 'PS', 'FT', 'HR', 'FR']
    for col in feature_cols:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].mean())

    print(f"✅ Data Cleaned! Using {len(df)} valid experiments.")

    # 6. Define Features (X) and Targets (y)
    X = df[feature_cols]
    y = df[targets]

    # 7. Split Data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 8. Train Model
    print("🚀 Training Random Forest Model...")
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # 9. Evaluate
    score = model.score(X_test, y_test)
    print(f"📊 Model Accuracy (R² Score): {score:.2f}")

    # 10. Save
    joblib.dump(model, MODEL_FILE)
    print(f"🎉 Model saved as '{MODEL_FILE}'. Now run 'streamlit run app.py'!")

if __name__ == "__main__":
    train_model()