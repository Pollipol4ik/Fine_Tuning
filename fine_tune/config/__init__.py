"""
Модуль конфигурации проекта.

Содержит все классы конфигурации и настройки проекта.
"""

from .base import (
    PROJ_ROOT,
    DATA_DIR,
    RAW_DATA_DIR,
    INTERIM_DATA_DIR,
    PROCESSED_DATA_DIR,
    EXTERNAL_DATA_DIR,
    MODELS_DIR,
    REPORTS_DIR,
    FIGURES_DIR,
    set_seed,
)

from .dataset_config import DatasetConfiguration
from .augmentation_config import DataAugmentationConfiguration
from .model_config import ModelConfiguration
from .training_config import TrainingConfiguration
from .experiment_config import ExperimentConfiguration
from .project_config import ProjectConfiguration

__all__ = [
    # Пути
    "PROJ_ROOT",
    "DATA_DIR",
    "RAW_DATA_DIR",
    "INTERIM_DATA_DIR",
    "PROCESSED_DATA_DIR",
    "EXTERNAL_DATA_DIR",
    "MODELS_DIR",
    "REPORTS_DIR",
    "FIGURES_DIR",
    # Утилиты
    "set_seed",
    # Конфигурации
    "DatasetConfiguration",
    "DataAugmentationConfiguration",
    "ModelConfiguration",
    "TrainingConfiguration",
    "ExperimentConfiguration",
    "ProjectConfiguration",
]

