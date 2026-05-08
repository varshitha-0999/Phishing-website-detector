# train_model.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
import joblib
import seaborn as sns
import matplotlib.pyplot as plt

# ─── Config ────────────────────────────────────────
DATA_PATH = "data/phishing_dataset.csv"       # change if needed
MODEL_PATH = "models/best_model.pkl"
RANDOM_STATE = 42

# ─── Load & Prepare ─────────────────────────────────
df = pd.read_csv(DATA_PATH)

# Most datasets use -1 legitimate / 1 phishing → map to 0/1
if df['Result'].min() < 0:
    df['Result'] = df['Result'].map({-1: 0, 1: 1})

X = df.drop('Result', axis=1)
y = df['Result']

print("Dataset shape:", X.shape)
print("Class distribution:\n", y.value_counts(normalize=True))

# ─── Split ──────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=RANDOM_STATE, stratify=y
)

# ─── Scale (important for LogisticRegression/SVM) ───
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# ─── Models to compare ──────────────────────────────
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1),
    "SVM": SVC(probability=True, random_state=RANDOM_STATE)
}

results = {}

for name, model in models.items():
    print(f"\nTraining {name}...")
    if name in ["Random Forest"]:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
    else:
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        y_proba = model.predict_proba(X_test_scaled)[:, 1] if hasattr(model, "predict_proba") else None

    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba) if y_proba is not None else None

    results[name] = {"accuracy": acc, "auc": auc}
    print(f"{name} Accuracy: {acc:.4f}  AUC: {auc:.4f}" if auc else f"{name} Accuracy: {acc:.4f}")
    print(classification_report(y_test, y_pred))

    # Optional: Confusion Matrix plot
    if name == "Random Forest":   # usually best
        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(6,5))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
        plt.title(f"Confusion Matrix - {name}")
        plt.xlabel("Predicted"); plt.ylabel("True")
        plt.savefig("confusion_matrix.png")
        plt.close()

# ─── Select & Save best model (usually RF wins) ─────
best_model_name = max(results, key=lambda k: results[k]["accuracy"])
best_model = models[best_model_name]

print(f"\nBest model: {best_model_name} with accuracy {results[best_model_name]['accuracy']:.4f}")

if best_model_name in ["Random Forest"]:
    joblib.dump(best_model, MODEL_PATH)
    joblib.dump(scaler, "models/scaler.pkl")   # even RF benefits sometimes
else:
    # For scaled models
    joblib.dump(best_model, MODEL_PATH)
    joblib.dump(scaler, "models/scaler.pkl")

print("Model saved →", MODEL_PATH)