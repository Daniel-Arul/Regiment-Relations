import csv
import os
from typing import Dict

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from vectorize_photos import vectorize_photos

def train_and_save(csv_path, output_dir, k_neighbors):
    if not os.path.exists(csv_path):
        header, csv_data = vectorize_photos()
        with open(csv_path, "w", newline="") as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(header)
            writer.writerows(csv_data)

    os.makedirs(output_dir, exist_ok=True)
    
    df = pd.read_csv(csv_path)
    X = df.loc[:, "NOSE_X":"RIGHT_FOOT_INDEX_Z"].to_numpy()
    y = df["EXERCISE"].to_numpy()

    models = {
        "knn": KNeighborsClassifier(n_neighbors=k_neighbors),
        "svm_rbf": SVC(kernel="rbf", probability=True, gamma="scale", C=10.0),
        "svm_linear": SVC(kernel="linear", probability=True, C=1.0),
        "log_reg": LogisticRegression(max_iter=2000, n_jobs=-1, multi_class="auto", solver="lbfgs"),
        "random_forest": RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1),
    }

    for name, model in models.items():
        model.fit(X, y)
        model_path = os.path.join(output_dir, f"{name}.joblib")
        joblib.dump(model, model_path)
        print(f"Saved {name} to {model_path}")

if __name__ == "__main__":
    train_and_save(csv_path="pose_analysis.csv", output_dir="trained_models", k_neighbors=3)
