# Fine_Tuner — Transfer Learning, эксперименты и локальный инференс (ONNX + Gradio)

Проект демонстрирует полный цикл классификации изображений (классы: ящерица, лягушка, змея): подготовка данных, обучение двух семейств моделей `timm` (ResNet и EfficientNet), перебор гиперпараметров в ноутбуке, воспроизводимость на датаклассах, экспорт лучшей модели в ONNX и локальный инференс через Gradio.

## 🚀 Что внутри
- **Датасет**: собственные изображения, ≥30 на класс; строгая структура папок.
- **Два семейства моделей**: `resnet50.a1_in1k`, `efficientnet_b0.ra_in1k` с заменой классификатора.
- **Transfer learning**: полная/частичная заморозка, аугментации `albumentations`.
- **Эксперименты**: ноутбук с гридом LR/BS/optimizer/scheduler, кривые обучения, accuracy и матрицы ошибок.
- **Воспроизводимость**: единая конфигурация (`ProjectConfiguration`), фиксированные сиды.
- **Экспорт ONNX** и **Gradio**‑приложение для локального инференса.

## 📁 Структура репозитория
```
├── README.md
├── requirements.txt
├── data/
│   └── raw/
│       └── amphibians/
│           ├── lizard/
│           ├── frog/
│           └── snake/
├── models/                    # *.pth, *.onnx, эксперименты и графики
├── notebooks/
│   └── experements.ipynb      # ноутбук с экспериментами
└── fine_tune/
    ├── config/                # датаклассы конфигураций
    ├── dataset.py             # загрузка/аугментации датасета
    └── modeling/
        ├── models/            # фабрика моделей
        ├── training/          # тренер и CLI обучения
        ├── metrics/           # метрики и визуализация
        ├── onnx_export.py     # экспорт и валидация ONNX
        └── gradio_app.py      # локальный инференс (Gradio)
```

## 🧪 Данные
- Положите изображения в `data/raw/amphibians/{lizard,frog,snake}`.
- Поддерживаемые форматы: `.jpg`, `.jpeg`, `.png`.
- Предобработка (resize + normalize) в обучении и инференсе согласована одной конфигурацией.

## 🔁 Воспроизводимость
Фиксируются генераторы случайных чисел (Python/NumPy/PyTorch) через `set_seed(42)`. Все параметры задаёт `ProjectConfiguration`; одна и та же конфигурация используется в тренере, экспорте и Gradio.

## 🛠 Установка
```bash
git clone <repository-url>
cd Fine_tuner
python -m venv venv
venv\Scripts\activate   # Windows
# source venv/bin/activate  # Linux/macOS
pip install -r requirements.txt
```

## ▶️ Обучение (CLI)
Запуск через `fine_tune/modeling/training/cli.py`:
```bash
# Обучение по умолчанию
python -m fine_tune.modeling.training.cli

# Явный выбор модели и стратегии заморозки
python -m fine_tune.modeling.training.cli --model-name "resnet50.a1_in1k" --freezing-strategy full

# Загрузка параметров из YAML (параметры маппятся на датаклассы)
python -m fine_tune.modeling.training.cli --config-path path/to/config.yaml
```
После обучения в `models/` появятся чекпоинты `*.pth`, кривые обучения `<model>_learning_curves.png`, суммарный отчёт `training_summary.json`.

## 🔬 Ноутбук с экспериментами
```bash
jupyter lab notebooks/experements.ipynb
```
В ноутбуке автоматизирован запуск серии экспериментов (LR/BS/optimizer/scheduler/freeze), агрегирование метрик и сохранение артефактов в `models/experiments/`:
- `experiments_results.csv`, `best_results.csv`, `full_experiments_results.json`, `experiment_summary.json`
- графики сравнения моделей и confusion matrix в `reports/figures/`

## 📦 Экспорт в ONNX
```bash
python -m fine_tune.modeling.onnx_export export-model --model-name resnet50.a1_in1k --input-size 3,224,224
```
Будет создан `models/<model_name>_best.onnx` и выполнена проверка инференса.

## 🌐 Локальный инференс (Gradio)
```bash
# Автопоиск лучшей модели по training_summary.json
python -m fine_tune.modeling.gradio_app launch-app --host 127.0.0.1 --port 7860

# Либо указать путь к ONNX явно
python -m fine_tune.modeling.gradio_app launch-app --model-path models/<model_name>_best.onnx
```
Особенности:
- Предобработка совпадает с обучением (resize + normalize).
- Вероятности сглажены softmax с ε, исключая 0%/100% в UI.

## 📊 Результаты и метрики
- Основная метрика: Accuracy; дополнительно Precision/Recall/F1.
- Матрицы ошибок: `reports/figures/confusion_matrix_<model>.png`.
- Кривые обучения: `models/<model>_learning_curves.png`.
- Сводные CSV/JSON: `models/experiments/`.

## 📎 Соответствие требованиям
- Два семейства `timm`, transfer learning с freeze/unfreeze и аугментациями.
- Accuracy + confusion matrix, кривые обучения, журналы метрик.
- Воспроизводимость (сиды, датаклассы, CLI), экспорт ONNX, локальный Gradio.

## ⚖️ Лицензия и данные
Данные собраны самостоятельно. Не используйте чужие изображения без разрешения. Без GPU выбирайте более лёгкие модели и меньше эпох.