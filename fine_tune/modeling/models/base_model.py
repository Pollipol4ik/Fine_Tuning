"""
Базовая модель для transfer learning.
"""

import torch
import torch.nn as nn
from typing import Optional
import timm
from loguru import logger


class BaseTransferLearningModel(nn.Module):
    """Базовая модель для transfer learning с замораживанием backbone"""
    
    def __init__(
        self,
        model_name: str,
        num_classes: int,
        pretrained: bool = True,
        freeze_backbone: bool = True
    ):
        super().__init__()
        
        self.model_name = model_name
        self.num_classes = num_classes
        self.freeze_backbone = freeze_backbone
        
        # Загружаем предобученную модель из timm с нужным количеством классов
        self.model = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=3,  # Устанавливаем 3 класса
            global_pool='avg'  # Глобальное усреднение
        )
        
        # Замораживаем backbone если нужно
        if freeze_backbone:
            self._freeze_backbone()
            logger.info(f"Backbone модели {model_name} заморожен")
        else:
            logger.info(f"Backbone модели {model_name} разморожен для дообучения")
    
    def _freeze_backbone(self):
        """Замораживает параметры backbone (все слои кроме классификатора)"""
        # Замораживаем все параметры кроме последнего слоя (классификатора)
        for name, param in self.model.named_parameters():
            if 'classifier' not in name and 'head' not in name and 'fc' not in name:
                param.requires_grad = False
    
    def unfreeze_backbone(self):
        """Размораживает параметры backbone для fine-tuning"""
        for param in self.model.parameters():
            param.requires_grad = True
        self.freeze_backbone = False
        logger.info(f"Backbone модели {self.model_name} разморожен")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Прямой проход"""
        # Прямой проход через всю модель
        output = self.model(x)
        return output
    
    def get_feature_extractor(self):
        """Возвращает модель без последнего слоя для извлечения признаков"""
        # Создаем копию модели без классификатора
        feature_extractor = timm.create_model(
            self.model_name,
            pretrained=False,
            num_classes=0,
            global_pool='avg'
        )
        # Копируем веса backbone
        state_dict = self.model.state_dict()
        # Удаляем веса классификатора
        feature_dict = {k: v for k, v in state_dict.items() if 'classifier' not in k and 'head' not in k and 'fc' not in k}
        feature_extractor.load_state_dict(feature_dict, strict=False)
        return feature_extractor

