"""
Конфигурация для обучения моделей.
"""

from dataclasses import dataclass


@dataclass
class TrainingConfiguration:
    """Конфигурация для обучения"""
    # Основные параметры
    epochs: int = 5
    learning_rate: float = 0.01
    weight_decay: float = 1e-4
    
    # Оптимизатор
    optimizer: str = "adamw"  # adam, adamw, sgd
    momentum: float = 0.9  # для SGD
    
    # Планировщик
    scheduler: str = "cosine"  # cosine, step, plateau
    step_size: int = 10  # для step scheduler
    gamma: float = 0.1  # для step scheduler
    patience: int = 5  # для plateau scheduler
    
    # Ранняя остановка
    early_stopping_patience: int = 10
    min_delta: float = 0.001
    
    # Другие параметры
    gradient_clip_norm: float = 1.0

