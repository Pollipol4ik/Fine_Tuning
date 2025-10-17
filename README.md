# Fine_Tuning — Transfer Learning для классификации изображений амфибий

Проект для дообучения предварительно обученных моделей из библиотеки `timm` с использованием transfer learning для классификации изображений ящериц, лягушек и змей. Включает экспериментирование с архитектурами, аугментацию, экспорт в ONNX и веб-интерфейс на Gradio.

## 🚀 Основные возможности

- **Transfer Learning**: Дообучение моделей (ResNet, EfficientNet) из `timm`
- **Стратегии замораживания**: Замораживание/размораживание backbone
- **Аугментация данных**: Albumentations для train/val/test конвейеров
- **Эксперименты**: Jupyter-ноутбук для сравнения моделей и гиперпараметров
- **Экспорт в ONNX**: Конвертация и проверка ONNX
- **Веб-интерфейс**: Gradio-приложение для инференса
- **Воспроизводимость**: Единая конфигурация и фиксированный seed

## 📁 Структура проекта

```
├── Makefile
├── README.md
├── requirements.txt
├── pyproject.toml
│
├── data/
│   └── raw/
│       └── amphibians/
│           ├── lizard/  # изображения ящериц 
│           ├── frog/    # изображения лягушек
│           └── snake/   # изображения змей
│
├── models/              # чекпоинты .pth, экспорт .onnx, summary.json
│
├── notebooks/
│   └── model_comparison_experiments.ipynb
│
└── fine_tune/
    ├── __init__.py
    ├── config/
    │   ├── base.py
    │   ├── dataset_config.py
    │   ├── augmentation_config.py
    │   ├── model_config.py
    │   ├── training_config.py
    │   ├── experiment_config.py
    │   └── project_config.py
    ├── dataset.py              # Datasets и DataLoader'ы
    └── modeling/
        ├── training/
        │   ├── cli.py          # CLI для обучения (Typer)
        │   └── trainer.py      # Класс тренера
        ├── models/             # ResNet/EfficientNet и фабрика моделей
        ├── onnx_export.py      # Экспорт и верификация ONNX
        └── gradio_app.py       # Веб-приложение Gradio
```

## 🛠️ Установка и настройка

### 1) Клонирование и окружение
```bash
git clone <repository-url>
cd Fine_tuner
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
# source venv/bin/activate
```

### 2) Установка зависимостей
```bash
pip install -r requirements.txt
```

### 3) Подготовка датасета амфибий
Разместите изображения по классам в `data/raw/amphibians`:
```
data/raw/amphibians/
├── lizard/
├── frog/
└── snake/
```
Допустимые расширения: `.jpg`, `.jpeg`, `.png`.

При необходимости можно сгенерировать структуру папок:
```bash
python -m fine_tune.dataset create-sample-data
```

## ▶️ Обучение
Запуск обучения через CLI (Typer) из `fine_tune/modeling/training/cli.py`:
```bash
# Базовый запуск с конфигурацией по умолчанию
python -m fine_tune.modeling.training.cli

# Указать конкретную модель (как в timm)
python -m fine_tune.modeling.training.cli --model-name "resnet50.a1_in1k"

# Указать конфиг (yaml) при наличии и стратегию заморозки
python -m fine_tune.modeling.training.cli --config-path path/to/config.yaml --freezing-strategy partial
```
Результаты и сводка сохраняются в `models/` (например, `training_summary.json`, `*.pth`).

## 📦 Экспорт модели в ONNX
```bash
# Экспорт лучшего чекпоинта модели в ONNX
python -m fine_tune.modeling.onnx_export export-model --model-name resnet50.a1_in1k --input-size 3,224,224
```
Файл будет сохранён как `models/resnet50.a1_in1k_best.onnx`.

## 🌐 Запуск веб-приложения Gradio
```bash
# Автопоиск лучшей ONNX модели по summary
python -m fine_tune.modeling.gradio_app launch-app --host 127.0.0.1 --port 7860

# Явно указать путь к ONNX
python -m fine_tune.modeling.gradio_app launch-app --model-path models/resnet50.a1_in1k_best.onnx
```
Откройте браузер и перейдите на `http://127.0.0.1:7860`.

## 🔬 Экспериментирование (Jupyter)
```bash
jupyter lab notebooks/model_comparison_experiments.ipynb
```


## ⚙️ Конфигурация
Конфиг собирается из датаклассов:
```python
from fine_tune.config import ProjectConfiguration
config = ProjectConfiguration()
config.data.batch_size = 32
config.training.learning_rate = 1e-3
config.model.model_names = ["resnet50.a1_in1k", "efficientnet_b0.ra_in1k"]
```
Ключевые блоки: `DatasetConfiguration`, `DataAugmentationConfiguration`, `ModelConfiguration`, `TrainingConfiguration`, `ExperimentConfiguration`.

## 📈 Метрики и результаты
- **Accuracy**, **Precision/Recall/F1**, **Confusion Matrix**
- Кривые обучения сохраняются в `models/*_learning_curves.png`
- Сводка лучших моделей — `models/training_summary.json`

## 🔧 Makefile (опционально)
```bash
make install            # Установка зависимостей
make train              # Обучение (если настроено)
make export-onnx-resnet # Экспорт ONNX для ResNet
make export-onnx-efficientnet # Экспорт ONNX для EfficientNet
make launch-app         # Запуск Gradio
```