import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import LeaveOneOut
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------
# Načtení embeddingů
# ---------------------------------------------------------

X = np.load("data/bcr_embeddings.npy")
y = np.load("data/labels.npy")


# ---------------------------------------------------------
# Label encoding
# ---------------------------------------------------------

classes = np.unique(y)

class_to_idx = {
    label: idx
    for idx, label in enumerate(classes)
}

idx_to_class = {
    idx: label
    for label, idx in class_to_idx.items()
}

y_encoded = np.array([
    class_to_idx[label]
    for label in y
])


# ---------------------------------------------------------
# Definice modelu
# ---------------------------------------------------------

class FusionClassifier(nn.Module):

    def __init__(self, input_dim, num_classes):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(input_dim, 128),
            nn.ReLU(),

            nn.Linear(128, 64),
            nn.ReLU(),

            nn.Linear(64, num_classes)
        )

    def forward(self, x):

        return self.network(x)


# ---------------------------------------------------------
# Leave-One-Out validace
# ---------------------------------------------------------

loo = LeaveOneOut()

y_true = []
y_pred = []

device = "cuda" if torch.cuda.is_available() else "cpu"

for train_idx, test_idx in loo.split(X):

    X_train = X[train_idx]
    X_test = X[test_idx]

    y_train = y_encoded[train_idx]
    y_test = y_encoded[test_idx]

    # standardizace
    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # torch tensors
    X_train = torch.tensor(
        X_train,
        dtype=torch.float32
    ).to(device)

    y_train = torch.tensor(
        y_train,
        dtype=torch.long
    ).to(device)

    X_test = torch.tensor(
        X_test,
        dtype=torch.float32
    ).to(device)

    # model
    model = FusionClassifier(
        input_dim=X.shape[1],
        num_classes=len(classes)
    ).to(device)

    optimizer = optim.Adam(
        model.parameters(),
        lr=1e-3
    )

    loss_fn = nn.CrossEntropyLoss()

    # trénování
    epochs = 30

    for epoch in range(epochs):

        model.train()

        pred = model(X_train)

        loss = loss_fn(pred, y_train)

        optimizer.zero_grad()

        loss.backward()

        optimizer.step()

    # inference
    model.eval()

    with torch.no_grad():

        pred = model(X_test)

        pred_class = torch.argmax(
            pred,
            dim=1
        ).cpu().item()

    y_true.append(
        idx_to_class[y_test[0]]
    )

    y_pred.append(
        idx_to_class[pred_class]
    )


# ---------------------------------------------------------
# Vyhodnocení
# ---------------------------------------------------------

accuracy = accuracy_score(
    y_true,
    y_pred
)

print(f"Accuracy: {accuracy:.3f}")

print("\nClassification report:")

print(
    classification_report(
        y_true,
        y_pred
    )
)

print("\nConfusion matrix:")

print(
    confusion_matrix(
        y_true,
        y_pred
    )
)