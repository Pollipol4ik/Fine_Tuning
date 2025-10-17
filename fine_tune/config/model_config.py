"""
Конфигурация для моделей.
"""

from dataclasses import dataclass, field
from typing import List


@dataclass
class ModelConfiguration:
    """Конфигурация для модели"""
    # Архитектуры моделей (из разных семейств timm)
    model_names: List[str] = field(default_factory=lambda: [
        "resnet50.a1_in1k",  # ResNet семейство
        "efficientnet_b0.ra_in1k"  # EfficientNet семейство
    ])
    
    # Transfer learning настройки
    pretrained: bool = True
    freeze_backbone: bool = True  # Замораживаем backbone, обучаем только classifier

