# Fine_Tuning — transfer learning и локальный инференс ONNX

Проект демонстрирует полный цикл решения задачи классификации изображений (ящерица, лягушка, змея): сбор и описание данных, эксперименты с двумя семействами моделей `timm`, обучение с аугментациями, воспроизводимость, экспорт лучшей модели в ONNX и локальное приложение на Gradio.

## 🚀 Что внутри
- **Датасет**: собственные изображения ≥3 классов, ≥30 на класс; описание и структура данных.
- **Модели из разных семейств**: например, ResNet и EfficientNet (можно заменить на любые из `timm`).
- **Transfer learning**: заморозка/разморозка слоёв, аугментации `albumentations`.
- **Эксперименты**: ноутбук с подбором гиперпараметров, кривыми обучения, accuracy и матрицами ошибок.
- **Воспроизводимость**: единая конфигурация на датаклассах и фиксированные сиды.
- **Экспорт ONNX** и **локальный Gradio**-инференс на CPU.

## 📁 Структура репозитория
```
├── README.md
├── requirements.txt
├── data/
│   ├── README.md              # описание набора данных
│   └── raw/amphibians/
│       ├── lizard/
│       ├── frog/
│       └── snake/
├── models/                    # *.pth, *.onnx, training_summary.json, артефакты
├── notebooks/
│   └── fine_tuning_experiments.ipynb
└── fine_tune/
    ├── config/                # дата-классы конфигураций
    ├── dataset.py             # Dataset и конвейеры аугментаций
    └── modeling/
        ├── training/          # тренер и CLI для обучения
        ├── onnx_export.py     # экспорт и проверка ONNX
        └── gradio_app.py      # локальное приложение Gradio
```

## 🧪 Данные
- Сырые изображения раскладываются по папкам классов: `data/raw/amphibians/{lizard,frog,snake}`.
- Предобработка: `Resize(H,W)` и `Normalize(mean,std)` — те же параметры используются и при инференсе в Gradio, чтобы избежать рассинхронизации.
- Допустимые форматы: `.jpg`, `.jpeg`, `.png`.

## 🔁 Воспроизводимость
Все генераторы случайных чисел фиксируются через конфигурацию: Python `random`, NumPy и PyTorch. Конфигурацию проекта собирает датакласс `ProjectConfiguration`, откуда параметры подтягиваются и в обучение, и в инференс.

## 🛠 Установка
```bash
git clone <repository-url>
cd Fine_tuner
python -m venv venv
venv\\Scripts\\activate  # Windows
# source venv/bin/activate # Linux/macOS
pip install -r requirements.txt
```

## ▶️ Обучение и оценка
Запуск через CLI в `fine_tune/modeling/training/cli.py`:
```bash
# Обучение по умолчанию
python -m fine_tune.modeling.training.cli

# Выбор модели из timm и стратегия заморозки
python -m fine_tune.modeling.training.cli --model-name "resnet50.a1_in1k" --freezing-strategy partial

# Задать YAML-конфиг (параметры на датаклассах)
python -m fine_tune.modeling.training.cli --config-path path/to/config.yaml
```
После обучения в `models/` сохраняются: чекпоинты `*.pth`, кривые обучения, `training_summary.json` (с указанием лучшей модели и метрик), а также матрицы ошибок.

## 📦 Экспорт в ONNX
```bash
python -m fine_tune.modeling.onnx_export export-model --model-name resnet50.a1_in1k --input-size 3,224,224
```
Экспорт создаст `models/<model_name>_best.onnx` и проверит корректность формы и инференса.

## 🌐 Локальный инференс (Gradio)
```bash
# Автоматический поиск лучшей модели по training_summary.json
python -m fine_tune.modeling.gradio_app launch-app --host 127.0.0.1 --port 7860

# Либо указать путь к ONNX явно
python -m fine_tune.modeling.gradio_app launch-app --model-path models/<model_name>_best.onnx
```
Особенности инференса:
- Предобработка изображений идентична обучению (resize + normalize из конфигурации).
- Вероятности выводятся из softmax c температурным сглаживанием и малым ε, исключающим насыщение 0/100%. Поэтому в UI не должны появляться ровно 100%.

## 🔬 Ноутбук с экспериментами
```bash
jupyter lab notebooks/fine_tuning_experiments.ipynb
```
Содержит: сравнение минимум двух семейств `timm`, кривые обучения, accuracy и confusion matrix, подбор гиперпараметров и выводы.

## 📊 Результаты
- Метрики: Accuracy (основная), а также Precision/Recall/F1 при необходимости.
- Матрицы ошибок и кривые обучения сохраняются в `models/`.
- Резюме экспериментов и лучшей модели — `models/training_summary.json`.

## 📎 ТЗ — соответствие пунктам
- Структурированный репозиторий с отдельной папкой для приложения и экспериментов.
- Два семейства моделей `timm`, transfer learning с аугментациями; стратегии заморозки описаны в ноутбуке.
- Оценка эффективности: accuracy + confusion matrix, кривые обучения и логирование.
- Воспроизводимость: фиксированные сиды и параметризация через датаклассы + CLI.
- Экспорт лучшей модели в ONNX и локальный Gradio с совпадающей предобработкой.
- Инструкции по установке/запуску приведены в README.

## ⚖️ Лицензия и оригинальность
Данные собраны самостоятельно; использование чужих изображений для обучения запрещено. При отсутствии GPU рекомендуется выбрать более лёгкие модели и меньше эпох. За вдумчивый анализ и оригинальные аугментации можно получить бонус.