import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.ensemble import RandomForestClassifier
import pickle

# -----------------------------
# 1. LOAD DATASET
# -----------------------------
print("Loading dataset...")
df = pd.read_csv("Crop_recommendation.csv")

# X → features, y → label
X = df.drop("label", axis=1)
y = df["label"]

# Convert crop names to numbers exactly like your original model
# So your crop_dict in app.py continues to work
crop_to_num = {
    crop: i+1 for i, crop in enumerate(sorted(y.unique()))
}
num_to_crop = {v: k for k, v in crop_to_num.items()}

y = y.map(crop_to_num)

# -----------------------------
# 2. SCALERS (IMPORTANT!)
# Your old project uses:
#  - MinMaxScaler first
#  - StandardScaler second
# -----------------------------
print("Training scalers...")

minmax_scaler = MinMaxScaler()
standard_scaler = StandardScaler()

X_minmax = minmax_scaler.fit_transform(X)
X_scaled = standard_scaler.fit_transform(X_minmax)

# -----------------------------
# 3. TRAIN MODEL
# Same model type as before
# -----------------------------
print("Training RandomForest model...")

model = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    max_depth=None
)

model.fit(X_scaled, y)

# -----------------------------
# 4. SAVE PICKLE FILES
# These MUST be named exactly like your app.py expects
# -----------------------------
print("Saving model files...")

pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(standard_scaler, open("standscaler.pkl", "wb"))
pickle.dump(minmax_scaler, open("minmaxscaler.pkl", "wb"))

# Save label mapping (optional but useful)
pickle.dump(num_to_crop, open("labelmap.pkl", "wb"))

print("\nAll files have been created successfully:")
print(" - model.pkl")
print(" - standscaler.pkl")
print(" - minmaxscaler.pkl")
print(" - labelmap.pkl")
print("\nYou can now move them into your model_files/ folder and run the web app!")
