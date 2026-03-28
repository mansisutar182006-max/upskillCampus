import numpy as np
import os
from sklearn.svm import SVC
import pickle

DATASET_PATH = 'data'

X = []
y = []

print("📂 Loading dataset...")

# Load all gesture data
for gesture in os.listdir(DATASET_PATH):
    gesture_path = os.path.join(DATASET_PATH, gesture)

    # ✅ ADD THIS LINE
    if not os.path.isdir(gesture_path):
        continue

    for file in os.listdir(gesture_path):
        file_path = os.path.join(gesture_path, file)

        keypoints = np.load(file_path)
        X.append(keypoints)
        y.append(gesture)

# Convert to numpy
X = np.array(X)
y = np.array(y)

print("📊 Dataset loaded!")
print("Samples:", len(X))
print("Classes:", set(y))

# Check minimum condition
if len(set(y)) < 2:
    print("❌ Need at least 2 gestures to train!")
    exit()

# Train model
print("🚀 Training model...")
model = SVC(kernel='linear', probability=True)

model.fit(X, y)

# Save model
with open("gesture_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("✅ Model trained successfully!")
print("💾 Saved as gesture_model.pkl")