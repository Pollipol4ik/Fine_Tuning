"""
EfficientNet модели для transfer learning.
"""

from loguru import logger
from .base_model import BaseTransferLearningModel


class EfficientNetTransferLearningModel(BaseTransferLearningModel):
    """EfficientNet модель для transfer learning"""
    
    def __init__(
        self,
        num_classes: int,
        model_name: str = "efficientnet_b0.ra_in1k",
        pretrained: bool = True,
        freeze_backbone: bool = True,
    ):
        super().__init__(
            model_name=model_name,
            num_classes=num_classes,
            pretrained=pretrained,
            freeze_backbone=freeze_backbone,
        )
        logger.info(f"Создана EfficientNet модель: {model_name}")

