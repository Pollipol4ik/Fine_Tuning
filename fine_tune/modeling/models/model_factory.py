"""
Фабрика моделей и утилиты для работы с моделями.
"""

import torch.nn as nn
from typing import Optional, Tuple
from loguru import logger

from fine_tune.config import ModelConfiguration
from .base_model import BaseTransferLearningModel
from .resnet_model import ResNetTransferLearningModel
from .efficientnet_model import EfficientNetTransferLearningModel


def create_model(
    model_config: ModelConfiguration,
    num_classes: int,
    model_name: Optional[str] = None
) -> BaseTransferLearningModel:
    """Создает модель на основе конфигурации"""
    
    if model_name is None:
        model_name = model_config.model_names[0]
    
    # Определяем семейство модели и создаем соответствующую модель
    if "resnet" in model_name.lower():
        model = ResNetTransferLearningModel(
            num_classes=num_classes,
            model_name=model_name,
            pretrained=model_config.pretrained,
            freeze_backbone=model_config.freeze_backbone,
        )
    elif "efficientnet" in model_name.lower():
        model = EfficientNetTransferLearningModel(
            num_classes=num_classes,
            model_name=model_name,
            pretrained=model_config.pretrained,
            freeze_backbone=model_config.freeze_backbone,
        )
    else:
        # Универсальная модель для других архитектур
        model = BaseTransferLearningModel(
            model_name=model_name,
            num_classes=num_classes,
            pretrained=model_config.pretrained,
            freeze_backbone=model_config.freeze_backbone,
        )
    
    return model


def get_model_info(model: BaseTransferLearningModel) -> dict:
    """Возвращает информацию о модели"""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = total_params - trainable_params
    
    return {
        "model_name": model.model_name,
        "num_classes": model.num_classes,
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "frozen_parameters": frozen_params,
        "freeze_backbone": model.freeze_backbone
    }


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    """Подсчитывает общее количество параметров и обучаемых параметров"""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params


def print_model_summary(model: nn.Module, input_size: Tuple[int, int, int] = (3, 224, 224)):
    """Выводит краткую сводку о модели"""
    total_params, trainable_params = count_parameters(model)
    frozen_params = total_params - trainable_params
    
    logger.info("=" * 50)
    logger.info("СВОДКА МОДЕЛИ")
    logger.info("=" * 50)
    logger.info(f"Архитектура: {model.model_name if hasattr(model, 'model_name') else 'Unknown'}")
    logger.info(f"Входной размер: {input_size}")
    logger.info(f"Количество классов: {model.num_classes if hasattr(model, 'num_classes') else 'Unknown'}")
    logger.info(f"Всего параметров: {total_params:,}")
    logger.info(f"Обучаемых параметров: {trainable_params:,}")
    logger.info(f"Замороженных параметров: {frozen_params:,}")
    logger.info(f"Процент обучаемых: {100 * trainable_params / total_params:.2f}%")
    logger.info("=" * 50)

