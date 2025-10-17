"""
CLI интерфейс для обучения моделей.
"""

import json
import warnings
import urllib3
from pathlib import Path
from typing import Optional

import typer
import yaml
from loguru import logger

# Подавляем предупреждения
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*pin_memory.*")
warnings.filterwarnings("ignore", message=".*CUDA is not available.*")
warnings.filterwarnings("ignore", message=".*deprecated.*")
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# Настраиваем PyTorch для подавления предупреждений
import os
os.environ['PYTHONWARNINGS'] = 'ignore'

from fine_tune.config import ProjectConfiguration, MODELS_DIR
from fine_tune.dataset import create_data_loaders
from .training_utils import train_single_model

app = typer.Typer()


@app.command()
def main(
    config_path: Optional[Path] = None,
    model_name: Optional[str] = None,
    freezing_strategy: Optional[str] = None,
):
    """Основная функция обучения"""
    
    # Настраиваем логирование - показываем только важные сообщения
    logger.remove()
    logger.add(
        lambda msg: print(msg, end=""),
        format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
        level="INFO",
        filter=lambda record: record["level"].name in ["INFO", "WARNING", "ERROR"]
    )
    
    # Загружаем конфигурацию
    if config_path and config_path.exists():
        with open(config_path, 'r', encoding='utf-8') as f:
            config_dict = yaml.safe_load(f)
        config = ProjectConfiguration(**config_dict)
    else:
        config = ProjectConfiguration()
    
    # Переопределяем модель если указана
    if model_name:
        config.model.model_names = [model_name]
    
    logger.info("Конфигурация загружена")
    logger.info(f"Модели для обучения: {config.model.model_names}")
    
    # Создаем DataLoader'ы
    train_loader, val_loader, test_loader = create_data_loaders(
        config.data, 
        config.augmentation, 
        config.experiment.seed
    )
    
    # Обучаем каждую модель
    all_results = []
    
    for model_name in config.model.model_names:
        try:
            results = train_single_model(
                config=config,
                model_name=model_name,
                train_loader=train_loader,
                val_loader=val_loader,
                test_loader=test_loader,
            )
            all_results.append(results)
            
        except Exception as e:
            logger.error(f"Ошибка при обучении модели {model_name}: {e}")
            continue
    
    # Анализируем результаты
    if all_results:
        logger.info("=" * 50)
        logger.info("РЕЗУЛЬТАТЫ ОБУЧЕНИЯ")
        logger.info("=" * 50)
        
        best_model = max(all_results, key=lambda x: x['test_metrics']['accuracy'])
        
        for results in all_results:
            model_name = results['model_name']
            test_acc = results['test_metrics']['accuracy']
            logger.info(f"{model_name}: Test Accuracy = {test_acc:.4f}")
        
        logger.info(f"Лучшая модель: {best_model['model_name']} (Accuracy: {best_model['test_metrics']['accuracy']:.4f})")
        
        # Сохраняем сводку
        summary = {
            'best_model': best_model['model_name'],
            'best_accuracy': best_model['test_metrics']['accuracy'],
            'all_results': all_results
        }
        
        summary_path = MODELS_DIR / "training_summary.json"
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False, default=str)
        
        logger.info(f"Сводка сохранена: {summary_path}")
    
    logger.success("Обучение завершено!")


if __name__ == "__main__":
    app()











