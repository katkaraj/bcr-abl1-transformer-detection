import matplotlib.pyplot as plt
from sklearn.metrics import auc, roc_curve


def plot_roc_curve(y_true, y_prob):

    fpr, tpr, _ = roc_curve(y_true, y_prob)

    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(6, 6))

    plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")

    plt.plot([0, 1], [0, 1], linestyle="--")

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")

    plt.legend()
    plt.tight_layout()
    plt.show()