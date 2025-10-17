"""
Утилиты для обучения моделей.
"""

import json
from typing import Dict
from loguru import logger

from fine_tune.config import ProjectConfiguration, MODELS_DIR
from fine_tune.modeling.metrics import ModelPerformanceEvaluator
from .trainer import ModelTrainer


def train_single_model(
    config: ProjectConfiguration,
    model_name: str,
    train_loader,
    val_loader,
    test_loader,
) -> Dict:
    """Обучает одну модель"""
    logger.info(f"Обучаем модель: {model_name}")
    
    # Создаем тренер
    trainer = ModelTrainer(config)
    
    # Настраиваем модель
    trainer.setup_model(model_name)
    trainer.setup_optimizer_and_scheduler()
    
    # Обучаем
    training_results = trainer.train(train_loader, val_loader, model_name)
    
    # Сохраняем лучшую модель
    model_path = trainer.save_best_model(model_name)
    
    # Оцениваем на тестовом наборе
    evaluator = ModelPerformanceEvaluator(trainer.model, trainer.device, config.data.class_names)
    test_metrics = evaluator.evaluate(test_loader, trainer.criterion)
    
    # Сохраняем результаты
    results = {
        'model_name': model_name,
        'model_path': str(model_path),
        'training_results': training_results,
        'test_metrics': test_metrics,
        'config': config
    }
    
    # Сохраняем в JSON
    results_path = MODELS_DIR / f"{model_name}_results.json"
    with open(results_path, 'w', encoding='utf-8') as f:
        json_results = json.loads(json.dumps(results, default=str))
        json.dump(json_results, f, indent=2, ensure_ascii=False)
    
    logger.info(f"Результаты сохранены: {results_path}")
    
    return results











