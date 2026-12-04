# \# STS CV: эксперимент детекции объектов

# 

# Подготовка мини-выборки и воспроизводимый запуск Ultralytics YOLO с логами в TensorBoard.

# 

# \## Структура

# 

# \- `src/`: проверка, подготовка данных, эксперимент

# \- `configs/`: параметры обучения

# \- `test\_data/`: исходная мини-выборка

# \- `annotations\_fixed/`: исправленная разметка

# \- `reports/`: отчёт, manifest, примеры боксов, заметки

# \- `tests/`: тесты

# 

# \## Установка (Windows, PowerShell, Python 3.13)

# 

# ```powershell

# git clone https://github.com/janemir/sts-cv-experiment.git

# cd sts-cv-experiment

# py -3.13 -m venv .venv

# .\\.venv\\Scripts\\Activate.ps1

# python -m pip install --upgrade pip

# pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu

# python -m pytest -q

# ```

# 

# \## Подготовка данных

# 

# ```powershell

# python -m src.prepare\_dataset --input test\_data/traffic\_v5\_mini --output data/processed --seed 42

# ```

# 

# Изображения берутся из `test\_data/traffic\_v5\_mini`, исправленная разметка из `annotations\_fixed/labels`. Оригиналы не изменяются. Результат: `data/processed/`, `reports/dataset\_report.md`, `reports/manifest.sha256`.

# 

# Проверка и визуализация исправленной разметки:

# 

# ```powershell

# New-Item -ItemType Directory -Force data\\raw\\traffic\_v5\_fixed\\labels

# Copy-Item test\_data\\traffic\_v5\_mini\\images data\\raw\\traffic\_v5\_fixed -Recurse -Force

# Copy-Item test\_data\\traffic\_v5\_mini\\classes.txt data\\raw\\traffic\_v5\_fixed

# Copy-Item annotations\_fixed\\labels\\\*.txt data\\raw\\traffic\_v5\_fixed\\labels

# python -m src.validate\_labels --input data/raw/traffic\_v5\_fixed

# python -m src.visualize --input data/raw/traffic\_v5\_fixed

# ```

# 

# Готовые примеры лежат в `reports/samples/`.

# 

# \## Эксперимент

# 

# ```powershell

# python -m src.run\_experiment --config configs/yolo.yaml --data data/processed/dataset.yaml --dry-run

# python -m src.run\_experiment --config configs/yolo.yaml --data data/processed/dataset.yaml

# tensorboard --logdir runs

# ```

# 

# Веса `yolo26n.pt` скачиваются при первом обучении. Параметры задаются в `configs/yolo.yaml`, число эпох можно переопределить через `--epochs`.

# 

# \## Состав логов

# 

# Каждый запуск создаёт отдельную папку `runs/<дата-время>/`.

# 

# | Путь или тег | Содержимое |

# |---|---|

# | `run\_info.json`, Text `run\_info` | параметры, коммит, признак незакоммиченных изменений, хеши датасета, версии |

# | `dataset/\*\_images` | размер train, val, test |

# | `train/\*\_loss` | функции потерь на обучении по эпохам |

# | `val/\*\_loss` | функции потерь на валидации |

# | `metrics/precision`, `metrics/recall` | точность и полнота |

# | `metrics/mAP\_0.5`, `metrics/mAP\_0.5\_0.95` | mAP при IoU 0.5 и 0.5:0.95 |

# | `confusion\_matrix/\*` | матрицы ошибок |

# | `predictions/\*` | примеры предсказаний лучшей модели на val |

# | `train/weights/` | checkpoints `best.pt` и `last.pt` |

# 

# Dry-run проверяет конфиг и датасет и пишет параметры, без обучения.

# 

# \## Решения и ограничения

# 

# \- Разбиение с `seed 42`; серии кадров и снимки одной даты объединяются в группы по именам файлов, чтобы снизить риск утечки. Это эвристика.

# \- Выборка мала (28 / 6 / 6) и несбалансирована: преобладают `car` и `pedestrian`.

# \- В `val` есть только 6 из 11 классов: `bicycle`, `car`, `motorcycle`, `bus`, `truck`, `pedestrian`. Качество по остальным не оценивается.

# \- На примерах предсказаний часть людей ошибочно определяется как `ambulance`.

# \- Обучение на CPU, 3 эпохи: это проверка пайплайна, а не готовая модель.

# \- Test split в обучении и оценке не использовался.

# 

# \## Результат короткого запуска (val, best.pt)

# 

# | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |

# |---|---|---|---|

# | 0.707 | 0.511 | 0.542 | 0.292 |

# 

# У `pedestrian` recall равен 0 при 12 объектах в `val`.



