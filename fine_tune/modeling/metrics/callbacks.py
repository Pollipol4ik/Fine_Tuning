"""
Коллбэки для обучения моделей.
"""

import numpy as np
import matplotlib.pyplot as plt
from loguru import logger


class EarlyStoppingCallback:
    """Ранняя остановка обучения"""
    
    def __init__(self, patience: int = 10, min_delta: float = 0.001, mode: str = 'min'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        
        if mode == 'min':
            self.monitor_op = np.less
            self.min_delta *= -1
        else:
            self.monitor_op = np.greater
    
    def __call__(self, score: float) -> bool:
        """Проверяет, нужно ли остановить обучение"""
        if self.best_score is None:
            self.best_score = score
        elif self.monitor_op(score, self.best_score + self.min_delta):
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        
        return self.early_stop


class TrainingProgressTracker:
    """Отслеживание кривых обучения"""
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        """Сбрасывает историю"""
        self.train_losses = []
        self.val_losses = []
        self.train_accuracies = []
        self.val_accuracies = []
        self.learning_rates = []
        self.epochs = []
    
    def update(
        self, 
        epoch: int, 
        train_loss: float, 
        val_loss: float, 
        train_acc: float, 
        val_acc: float,
        lr: float
    ):
        """Обновляет историю"""
        self.epochs.append(epoch)
        self.train_losses.append(train_loss)
        self.val_losses.append(val_loss)
        self.train_accuracies.append(train_acc)
        self.val_accuracies.append(val_acc)
        self.learning_rates.append(lr)
    
    def plot_curves(self, save_path: str = None):
        """Строит графики кривых обучения"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Loss curves
        axes[0, 0].plot(self.epochs, self.train_losses, label='Train Loss', color='blue')
        axes[0, 0].plot(self.epochs, self.val_losses, label='Val Loss', color='red')
        axes[0, 0].set_title('Loss Curves')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # Accuracy curves
        axes[0, 1].plot(self.epochs, self.train_accuracies, label='Train Accuracy', color='blue')
        axes[0, 1].plot(self.epochs, self.val_accuracies, label='Val Accuracy', color='red')
        axes[0, 1].set_title('Accuracy Curves')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # Learning rate
        axes[1, 0].plot(self.epochs, self.learning_rates, label='Learning Rate', color='green')
        axes[1, 0].set_title('Learning Rate Schedule')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Learning Rate')
        axes[1, 0].legend()
        axes[1, 0].grid(True)
        axes[1, 0].set_yscale('log')
        
        # Combined metrics
        axes[1, 1].plot(self.epochs, self.train_losses, label='Train Loss', color='blue', alpha=0.7)
        axes[1, 1].plot(self.epochs, self.val_losses, label='Val Loss', color='red', alpha=0.7)
        ax2 = axes[1, 1].twinx()
        ax2.plot(self.epochs, self.train_accuracies, label='Train Acc', color='blue', linestyle='--', alpha=0.7)
        ax2.plot(self.epochs, self.val_accuracies, label='Val Acc', color='red', linestyle='--', alpha=0.7)
        axes[1, 1].set_title('Combined Metrics')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Loss')
        ax2.set_ylabel('Accuracy')
        axes[1, 1].legend(loc='upper left')
        ax2.legend(loc='upper right')
        axes[1, 1].grid(True)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Кривые обучения сохранены в {save_path}")
        
        plt.show()

