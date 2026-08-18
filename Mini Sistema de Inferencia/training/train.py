import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
from sklearn.metrics import classification_report
import joblib
import json


df = pd.read_csv("data/bank.csv", sep=';')

numeric_features = ["age", "balance", "campaign"]
categorical_features = ["job","marital","education","housing","loan"]

features = numeric_features + categorical_features
target = "y"

X = df[features].copy()
y = (df[target] == "yes").astype(int)

print(X.shape, y.shape)
print(y.value_counts())

X_train, X_test, y_train, y_test = train_test_split(
    X,y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("train:", X_train.shape, "Test:", X_test.shape)
print("Proporcion de 'yes' en train:", y_train.mean().round(3))
print("Proporcion de 'yes' en test:", y_test.mean().round(3))

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
    ]
)

pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced")),
])

pipeline.fit(X_train, y_train)

print("Modelo entrenado correctamente")


y_pred = pipeline.predict(X_test)

acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
rec = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("Accuracy:", round(acc,4))
print("Precision:", round(prec,4))
print("Recall:", round(rec,4))
print("F1-Score", round(f1,4))

print("\nReporte de clasificacion:")
print(classification_report(y_test, y_pred, target_names=["no", "yes"]))

joblib.dump(pipeline, "models/bank_marketing_pipeline.joblib")

metrics = {
    "accuracy": round(acc, 4),
    "precision": round(prec, 4),
    "recall": round(rec, 4),
    "f1_score": round(f1, 4),
    "n_train": X_train.shape[0],
    "n_test": X_test.shape[0],
}

with open("models/metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)
    
print("pipeline guardado en models/bank_marketing_pipeline.joblib")
print("metricas guardadas en models/metricas.json")