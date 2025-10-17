"""
Конфигурация для экспериментов.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List

from .base import MODELS_DIR


@dataclass
class ExperimentConfiguration:
    """Конфигурация для экспериментов"""
    # Воспроизводимость
    seed: int = 42
    deterministic: bool = True
    
    # Логирование
    log_interval: int = 10
    save_interval: int = 5

    # Сохранение моделей
    save_best_only: bool = True
    save_last: bool = True
    
    # Метрики
    metrics: List[str] = field(default_factory=lambda: ["accuracy", "f1", "precision", "recall"])
    
    # Экспорт
    export_onnx: bool = True
    onnx_export_path: Path = MODELS_DIR / "model.onnx"

