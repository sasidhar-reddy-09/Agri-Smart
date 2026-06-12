import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# ── Load data ──────────────────────────────────────────────────────────────
df = pd.read_csv('dataset/Crop_recommendation.csv')
df.dropna(inplace=True)

FEATURES = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
X = df[FEATURES].values
le = LabelEncoder()
y = le.fit_transform(df['label'])

# ── Split & scale ──────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

# ── Train models ───────────────────────────────────────────────────────────
models = {
    'Decision Tree':     DecisionTreeClassifier(random_state=42),
    'Random Forest':     RandomForestClassifier(n_estimators=100, random_state=42),
    'KNN':               KNeighborsClassifier(n_neighbors=5),
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
}

results = {}
for name, model in models.items():
    model.fit(X_train_s, y_train)
    preds = model.predict(X_test_s)
    acc   = accuracy_score(y_test, preds)
    results[name] = {'model': model, 'accuracy': acc}
    print(f"{name}: {acc:.4f}")
    print(classification_report(y_test, preds, target_names=le.classes_, zero_division=0))

# ── Save best model ────────────────────────────────────────────────────────
best_name = max(results, key=lambda k: results[k]['accuracy'])
print(f"\nBest model: {best_name} ({results[best_name]['accuracy']:.4f})")

joblib.dump({
    'model':    results[best_name]['model'],
    'scaler':   scaler,
    'encoder':  le,
    'features': FEATURES,
    'all_results': {k: v['accuracy'] for k, v in results.items()},
}, 'models/trained_model.pkl')

print("Model saved to models/trained_model.pkl")
