"""
Главная конфигурация проекта.
"""

from dataclasses import dataclass, field

from .base import MODELS_DIR, FIGURES_DIR
from .dataset_config import DatasetConfiguration
from .augmentation_config import DataAugmentationConfiguration
from .model_config import ModelConfiguration
from .training_config import TrainingConfiguration
from .experiment_config import ExperimentConfiguration


@dataclass
class ProjectConfiguration:
    """Главная конфигурация, объединяющая все остальные"""
    data: DatasetConfiguration = field(default_factory=DatasetConfiguration)
    augmentation: DataAugmentationConfiguration = field(default_factory=DataAugmentationConfiguration)
    model: ModelConfiguration = field(default_factory=ModelConfiguration)
    training: TrainingConfiguration = field(default_factory=TrainingConfiguration)
    experiment: ExperimentConfiguration = field(default_factory=ExperimentConfiguration)
    
    def __post_init__(self):
        """Создаем необходимые директории после инициализации"""
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)

