"""
ResNet модели для transfer learning.
"""

from loguru import logger
from .base_model import BaseTransferLearningModel


class ResNetTransferLearningModel(BaseTransferLearningModel):
    """ResNet модель для transfer learning"""
    
    def __init__(
        self,
        num_classes: int,
        model_name: str = "resnet50.a1_in1k",
        pretrained: bool = True,
        freeze_backbone: bool = True,
    ):
        super().__init__(
            model_name=model_name,
            num_classes=num_classes,
            pretrained=pretrained,
            freeze_backbone=freeze_backbone,
        )
        logger.info(f"Создана ResNet модель: {model_name}")

