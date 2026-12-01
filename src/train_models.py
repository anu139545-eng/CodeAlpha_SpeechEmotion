
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import (
    GroupShuffleSplit,
    GroupKFold,
    GridSearchCV
)
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

DATA_PATH = Path("data/processed/extracted_features.csv")
MODEL_DIR = Path("models")
OUTPUT_DIR = Path("outputs")

MODEL_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

print("\n========== EMOTIONSENSE AI ==========")
print("Loading extracted audio features...")

df = pd.read_csv(DATA_PATH)

X = df.filter(regex=r"^feature_\d+$")
y = df["emotion_name"]
groups = df["actor"]

encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

# Actor-independent holdout test split
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=5,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(X, y_encoded, groups)
)

X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]
y_train = y_encoded[train_idx]
y_test = y_encoded[test_idx]

groups_train = groups.iloc[train_idx]
test_actors = sorted(groups.iloc[test_idx].unique())

print("\nTest actors:", test_actors)
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

# Tune SVM using training actors only
print("\n========== SVM HYPERPARAMETER TUNING ==========")

svm_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("classifier", SVC(
        kernel="rbf",
        class_weight="balanced",
        probability=True,
        random_state=42
    ))
])

parameter_grid = {
    "classifier__C": [0.1, 1, 10, 30],
    "classifier__gamma": ["scale", "auto", 0.01, 0.001]
}

group_cv = GroupKFold(n_splits=5)

search = GridSearchCV(
    estimator=svm_pipeline,
    param_grid=parameter_grid,
    scoring="f1_macro",
    cv=group_cv,
    n_jobs=-1,
    verbose=1
)

search.fit(X_train, y_train, groups=groups_train)

best_svm = search.best_estimator_

print("\nBest SVM parameters:", search.best_params_)
print("Best CV Macro F1:", round(search.best_score_, 4))

# Other models
models = {
    "Tuned SVM": best_svm,

    "Random Forest": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", RandomForestClassifier(
            n_estimators=400,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ))
    ]),

    "Extra Trees": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", ExtraTreesClassifier(
            n_estimators=400,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ))
    ])
}

results = []
trained_models = {}

print("\n========== FINAL MODEL EVALUATION ==========")

for name, model in models.items():
    print(f"\nEvaluating {name}...")

    if name != "Tuned SVM":
        model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, average="macro", zero_division=0
    )
    recall = recall_score(
        y_test, predictions, average="macro", zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, average="macro", zero_division=0
    )

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "Macro_F1": f1
    })

    trained_models[name] = model

    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"Macro F1 : {f1:.4f}")

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        labels=np.arange(len(encoder.classes_)),
        target_names=encoder.classes_,
        zero_division=0
    ))

# Save comparison
results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT_DIR / "model_comparison.csv",
    index=False
)

# Select best model using Macro F1
best_name = results_df.loc[
    results_df["Macro_F1"].idxmax(), "Model"
]

best_model = trained_models[best_name]

joblib.dump(
    best_model,
    MODEL_DIR / "best_emotion_model.joblib"
)

joblib.dump(
    encoder,
    MODEL_DIR / "label_encoder.joblib"
)

# Save test predictions
best_predictions = best_model.predict(X_test)

test_results = pd.DataFrame({
    "actual": encoder.inverse_transform(y_test),
    "predicted": encoder.inverse_transform(best_predictions),
    "actor": groups.iloc[test_idx].values
})

test_results.to_csv(
    OUTPUT_DIR / "test_predictions.csv",
    index=False
)

# Save confusion matrix
cm = confusion_matrix(
    y_test,
    best_predictions,
    labels=np.arange(len(encoder.classes_))
)

pd.DataFrame(
    cm,
    index=encoder.classes_,
    columns=encoder.classes_
).to_csv(
    OUTPUT_DIR / "confusion_matrix.csv"
)

print("\n========== FINAL RESULT ==========")
print(results_df.to_string(index=False))
print("\nBest Model:", best_name)
print("Best SVM parameters:", search.best_params_)
print("\nEmotionSense AI training completed!")
