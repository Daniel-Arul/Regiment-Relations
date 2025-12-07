import os

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from vectorize_photos import vectorize_photos


def main():
    csv_path = "pose_analysis.csv"
    output_dir = "analysis_outputs"
    os.makedirs(output_dir, exist_ok=True)

    if not os.path.exists(csv_path):
        header, csv_data = vectorize_photos()
        pd.DataFrame(csv_data, columns=header).to_csv(csv_path, index=False)
    df = pd.read_csv(csv_path)

    X = df.loc[:, "NOSE_X":"RIGHT_FOOT_INDEX_Z"].to_numpy()
    y = df["EXERCISE"].to_numpy()

    models = {
        "knn": KNeighborsClassifier(n_neighbors=5),
        "svm_rbf": SVC(kernel="rbf", probability=True, gamma="scale", C=10.0),
        "svm_linear": SVC(kernel="linear", probability=True, C=1.0),
        "log_reg": LogisticRegression(max_iter=2000, n_jobs=-1, multi_class="auto", solver="lbfgs"),
        "random_forest": RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    rows = []
    for name, model in models.items():
        scores = cross_val_score(model, X, y, cv=cv, scoring="accuracy", n_jobs=-1)
        for i, score in enumerate(scores):
            rows.append({"model": name, "fold": i+1, "accuracy": float(score)})

    cv_results = pd.DataFrame(rows)
    summary = cv_results.groupby("model")["accuracy"].mean()

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(summary.index, summary.values, color="#2971ca")
    y_min = summary.values.min() - 0.02

    ax.set_ylim(y_min, 1.01)
    ax.set_ylabel("Accuracy")
    ax.set_title("Stratified K-Fold Accuracy by Model")
    ax.grid(axis="y", linestyle="--", alpha=0.5)


    plot_path = os.path.join(output_dir, "stratified_kfold.png")
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)

    print("saved plot to ", plot_path)


if __name__ == "__main__":
    main()
