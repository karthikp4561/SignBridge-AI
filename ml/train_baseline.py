import time
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

DATA_DIR = "data/processed"


def extract_summary_features(X):
    """Convert (N, 30, 225) sequences into (N, 900) summary vectors."""
    mean = X.mean(axis=1)
    std = X.std(axis=1)
    min_val = X.min(axis=1)
    max_val = X.max(axis=1)
    return np.concatenate([mean, std, min_val, max_val], axis=1)


def evaluate_model(name, model, X_train, y_train, X_test, y_test):
    model.fit(X_train, y_train)

    start = time.perf_counter()
    preds = model.predict(X_test)
    elapsed_ms = ((time.perf_counter() - start) / len(X_test)) * 1000

    acc = accuracy_score(y_test, preds)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_test, preds, average="macro", zero_division=0
    )
    print(
        f"{name:<15} | Acc: {acc*100:5.2f}% | Prec: {prec*100:5.2f}% | "
        f"Rec: {rec*100:5.2f}% | F1: {f1*100:5.2f}% | Inference: {elapsed_ms:.2f} ms/sample"
    )


def main():
    X_train = extract_summary_features(np.load(f"{DATA_DIR}/X_train.npy"))
    y_train = np.load(f"{DATA_DIR}/y_train.npy")
    X_test = extract_summary_features(np.load(f"{DATA_DIR}/X_test.npy"))
    y_test = np.load(f"{DATA_DIR}/y_test.npy")

    print("Running Classical ML Baselines on 50 ISL classes...\n")
    rf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    svm = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=10, random_state=42))

    evaluate_model("Random Forest", rf, X_train, y_train, X_test, y_test)
    evaluate_model("SVM (RBF)", svm, X_train, y_train, X_test, y_test)


if __name__ == "__main__":
    main()