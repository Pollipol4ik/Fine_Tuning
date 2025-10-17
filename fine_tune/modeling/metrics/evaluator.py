"""
Оценщик производительности модели на основе вычисления метрик на даталоадере.
"""

from typing import Dict, List, Optional

import numpy as np
import torch
from loguru import logger

from .metrics_calculator import ClassificationMetricsCalculator


class ModelPerformanceEvaluator:
    """Оценивает классификационную модель на заданном DataLoader."""

    def __init__(
        self,
        model: torch.nn.Module,
        device: torch.device,
        class_names: Optional[List[str]] = None,
    ) -> None:
        self.model = model
        self.device = device
        self.class_names = class_names or []

    @torch.no_grad()
    def evaluate(self, data_loader, criterion: torch.nn.Module) -> Dict:
        """
        Выполняет проход по data_loader, считает loss и сводные метрики.

        Returns:
            Dict с ключами: accuracy, precision, recall, f1, loss, confusion_matrix.
        """
        self.model.eval()

        metrics_calc = ClassificationMetricsCalculator(
            num_classes=len(self.class_names) if self.class_names else 0,
            class_names=self.class_names,
        )

        total_loss = 0.0
        num_batches = 0

        for batch in data_loader:
            inputs, targets = batch
            inputs = inputs.to(self.device)
            targets = targets.to(self.device)

            outputs = self.model(inputs)
            loss = criterion(outputs, targets)

            probabilities = torch.softmax(outputs, dim=1)
            predictions = torch.argmax(outputs, dim=1)

            metrics_calc.update(predictions, targets, probabilities)

            total_loss += float(loss.item())
            num_batches += 1

        metrics = metrics_calc.compute_metrics()
        avg_loss = total_loss / max(num_batches, 1)

        # Добавим loss в результирующий набор метрик
        metrics["loss"] = avg_loss

        logger.info(
            "Test metrics - Acc: {acc:.4f}, F1: {f1:.4f}, Loss: {loss:.4f}".format(
                acc=metrics.get("accuracy", 0.0),
                f1=metrics.get("f1", 0.0),
                loss=avg_loss,
            )
        )

        return metrics









