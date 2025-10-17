"""
Конфигурация для аугментации данных.
"""

from dataclasses import dataclass
from typing import Tuple


@dataclass
class DataAugmentationConfiguration:
    """Конфигурация для аугментации данных"""
    # Основные аугментации
    horizontal_flip: bool = True
    vertical_flip: bool = False
    rotation_limit: int = 15
    brightness_limit: float = 0.2
    contrast_limit: float = 0.2
    saturation_limit: float = 0.2
    hue_limit: float = 0.1
    
    # Дополнительные аугментации
    blur_limit: int = 3
    noise_limit: float = 0.1
    cutout_prob: float = 0.5
    cutout_size: float = 0.1
    
    # Нормализация
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406)
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225)

