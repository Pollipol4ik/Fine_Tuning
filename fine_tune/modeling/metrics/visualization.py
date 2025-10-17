"""
Простые утилиты визуализации и оценки размера модели.
"""

from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import torch


def plot_confusion_matrix(cm: np.ndarray, class_names: Optional[list] = None, title: str = "Confusion Matrix"):
    """Рисует матрицу ошибок."""
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(xticks=np.arange(cm.shape[1]), yticks=np.arange(cm.shape[0]))

    if class_names:
        ax.set_xticklabels(class_names, rotation=45, ha="right")
        ax.set_yticklabels(class_names)
    ax.set_title(title)
    ax.set_ylabel('True label')
    ax.set_xlabel('Predicted label')

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], 'd'), ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    fig.tight_layout()
    return ax


def calculate_model_size(model: torch.nn.Module) -> float:
    """Возвращает примерный размер модели (МБ) по числу параметров (fp32)."""
    num_params = sum(p.numel() for p in model.parameters())
    bytes_fp32 = 4
    size_mb = num_params * bytes_fp32 / (1024 ** 2)
    return size_mb



