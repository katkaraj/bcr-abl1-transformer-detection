from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------
# Načtení embeddingů a labelů
# ---------------------------------------------------------
X = np.load("data/X_embeddings.npy")
y = np.load("data/y_labels.npy")

labels = pd.read_csv("data/labels.csv")


# ---------------------------------------------------------
# Rozdělení datasetu podle pacientů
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
# Normalizace
# ---------------------------------------------------------
mean = X_train.mean(axis=0)
std = X_train.std(axis=0) + 1e-8

X_train = (X_train - mean) / std
X_test = (X_test - mean) / std


# ---------------------------------------------------------
# Převod do PyTorch
# ---------------------------------------------------------
X_train = torch.tensor(X_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)

y_train = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
y_test = torch.tensor(y_test, dtype=torch.float32).unsqueeze(1)


# ---------------------------------------------------------
# Definice modelu
# ---------------------------------------------------------
class FusionClassifier(nn.Module):

    def __init__(self, input_dim):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(128, 1)
        )

    def forward(self, x):
        return self.network(x)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = FusionClassifier(X_train.shape[1]).to(device)

criterion = nn.BCEWithLogitsLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)


# ---------------------------------------------------------
# Trénování
# ---------------------------------------------------------
epochs = 200
batch_size = 64

for epoch in range(epochs):

    model.train()

    permutation = torch.randperm(X_train.size(0))

    for i in range(0, X_train.size(0), batch_size):

        indices = permutation[i:i + batch_size]

        batch_x = X_train[indices].to(device)
        batch_y = y_train[indices].to(device)

        optimizer.zero_grad()

        outputs = model(batch_x)

        loss = criterion(outputs, batch_y)

        loss.backward()
        optimizer.step()

    print(f"Epoch {epoch+1}/{epochs} | Loss: {loss.item():.4f}")


# ---------------------------------------------------------
# Vyhodnocení
# ---------------------------------------------------------
model.eval()

with torch.no_grad():

    y_prob = torch.sigmoid(model(X_test.to(device))).cpu().numpy()
    y_pred = (y_prob > 0.5).astype(int)

acc = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_prob)

print(f"Accuracy: {acc:.3f}")
print(f"F1-score: {f1:.3f}")
print(f"ROC-AUC: {roc_auc:.3f}")
