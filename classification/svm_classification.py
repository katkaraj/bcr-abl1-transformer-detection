import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# ---------------------------------------------------------
# Načtení dat
# ---------------------------------------------------------
X = np.load("data/X_embeddings.npy")
y = np.load("data/y_labels.npy")

labels = pd.read_csv("data/labels.csv")


# ---------------------------------------------------------
# Rozdělení podle pacientů
# ---------------------------------------------------------
labels["patient_id"] = labels["file"].str.split("_").str[0]

patients = labels.groupby("patient_id")["label"].first().reset_index()

train_patients, test_patients = train_test_split(
    patients["patient_id"],
    test_size=0.2,
    stratify=patients["label"],
    random_state=42
)

train_mask = labels["patient_id"].isin(train_patients)
test_mask = labels["patient_id"].isin(test_patients)

X_train = X[train_mask.values]
X_test = X[test_mask.values]

y_train = y[train_mask.values]
y_test = y[test_mask.values]


# ---------------------------------------------------------
# Standardizace
# ---------------------------------------------------------
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# ---------------------------------------------------------
# SVM klasifikátor
# ---------------------------------------------------------
model = SVC(
    kernel="rbf",
    probability=True,
    C=1.0,
    gamma="scale",
    random_state=42
)

model.fit(X_train, y_train)


# ---------------------------------------------------------
# Predikce
# ---------------------------------------------------------
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]


# ---------------------------------------------------------
# Vyhodnocení
# ---------------------------------------------------------
acc = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_prob)

print(f"Accuracy: {acc:.3f}")
print(f"F1-score: {f1:.3f}")
print(f"ROC-AUC: {roc_auc:.3f}")