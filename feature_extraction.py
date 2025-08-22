import os
import numpy as np
import pandas as pd
from scipy.stats import skew, kurtosis
from PIL import Image

# Path to your dataset
dataset_path = r"C:\Users\kasiv\Desktop\Parkinson-Prediction-main\Parkinson-Prediction-main\dataset"

# Feature extraction function (20 features)
def extract_features(image_path):
    img = Image.open(image_path).convert("L")  # grayscale
    arr = np.array(img).flatten()  # flatten to 1D

    features = {
        "mean": np.mean(arr),
        "std": np.std(arr),
        "var": np.var(arr),
        "min": np.min(arr),
        "max": np.max(arr),
        "range": np.max(arr) - np.min(arr),
        "median": np.median(arr),
        "q1": np.percentile(arr, 25),
        "q3": np.percentile(arr, 75),
        "iqr": np.percentile(arr, 75) - np.percentile(arr, 25),
        "skewness": skew(arr),
        "kurtosis": kurtosis(arr),
        "energy": np.sum(arr**2),
        "entropy": -np.sum((arr/255) * np.log2((arr/255) + 1e-10)),
        "mad": np.mean(np.abs(arr - np.mean(arr))),
        "rms": np.sqrt(np.mean(arr**2)),
        "cov": np.std(arr) / (np.mean(arr) + 1e-10),
        "90th_percentile": np.percentile(arr, 90),
        "10th_percentile": np.percentile(arr, 10)
    }
    return features

# Collecting features
all_features = []
filenames = []

if not os.path.exists(dataset_path):
    print(f"❌ Dataset path not found: {dataset_path}")
else:
    for filename in os.listdir(dataset_path):
        if filename.lower().endswith((".png", ".jpg", ".jpeg")):
            file_path = os.path.join(dataset_path, filename)
            features = extract_features(file_path)
            all_features.append(features)
            filenames.append(filename)

# Convert to DataFrame
df = pd.DataFrame(all_features, index=filenames)

# Save to Excel
output_path = r"C:\Users\kasiv\Desktop\Parkinson-Prediction-main\features.xlsx"
df.to_excel(output_path)

print("✅ Feature extraction complete!")
print(f"Excel file saved at: {output_path}")
print("Here are first 5 rows of extracted features:\n")
print(df.head())
