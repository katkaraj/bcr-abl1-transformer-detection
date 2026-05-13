import matplotlib.pyplot as plt
import numpy as np
from sklearn.manifold import TSNE

# ---------------------------------------------------------
# Načtení embeddingů
# ---------------------------------------------------------

X = np.load("data/bcr_embeddings.npy")
y = np.load("data/labels.npy")


# ---------------------------------------------------------
# t-SNE redukce
# ---------------------------------------------------------

tsne = TSNE(
    n_components=2,
    perplexity=50,
    random_state=42,
    init="pca"
)

X_tsne = tsne.fit_transform(X)


# ---------------------------------------------------------
# Vizualizace
# ---------------------------------------------------------

plt.figure(figsize=(8, 6))

for label in np.unique(y):

    idx = y == label

    plt.scatter(
        X_tsne[idx, 0],
        X_tsne[idx, 1],
        label=label
    )

plt.xlabel("t-SNE1")
plt.ylabel("t-SNE2")

plt.title("t-SNE vizualizace embeddingů")

plt.legend()

plt.tight_layout()

plt.show()