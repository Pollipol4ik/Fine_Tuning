"""
Конфигурация для загрузки и обработки данных.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple

from .base import RAW_DATA_DIR


@dataclass
class DatasetConfiguration:
    """Конфигурация для загрузки и обработки данных"""
    dataset_path: Path = RAW_DATA_DIR / "amphibians"
    image_size: Tuple[int, int] = (224, 224)
    batch_size: int = 32
    num_workers: int = 4
    train_split: float = 0.8
    val_split: float = 0.1
    test_split: float = 0.1
    num_classes: int = 3
    class_names: List[str] = field(default_factory=lambda: ["lizard", "frog", "snake"])


