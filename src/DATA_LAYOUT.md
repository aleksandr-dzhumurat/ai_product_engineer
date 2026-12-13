# Датасеты и артефакты

Из корня репозитория используются три независимых каталога:

| Каталог | Переменная окружения | Содержимое |
| --- | --- | --- |
| `course_datasets/` | `COURSE_DATASETS_DIR` | Исходные учебные файлы, отзывы и метаданные Amazon, подготовленные разбиения и HF/Parquet-датасеты, итоговые таблицы WikiArt |
| `memes/` | `MEMES_DATASET_DIR` | Изображения мемов, отдельный необязательный Git LFS-датасет |
| `data/` | `DATA_DIR` | Обученные модели, эмбеддинги и другие кэши, журналы, результаты экспериментов, локальное состояние сервисов |

Учебные CSV вне WikiArt хранятся как `.csv.gz`. `pandas.read_csv(path)` определяет gzip по расширению автоматически. CSV-таблицы WikiArt сохраняют исходный формат `.csv`.

`course_datasets/` и `memes/` отслеживаются через Git LFS, `data/` исключён из Git. Все три каталога исключены из Docker build context. Данные передаются контейнерам через отдельные bind mounts. `data_bkp` — прежняя резервная копия, миграция её не меняет.

## Локальный запуск

Выполните из корня проекта:

```bash
export COURSE_DATASETS_DIR="$PWD/course_datasets"
export DATA_DIR="$PWD/data"
export MEMES_DATASET_DIR="$PWD/memes"
make run-jupyter
```

Makefile экспортирует `COURSE_DATASETS_DIR` из корня проекта по умолчанию. Ноутбуки определяют корень репозитория при запуске из корня или `jupyter_notebooks`; `root_data_dir` обозначает входные датасеты, `root_artifacts_dir` — генерируемые файлы. После обновления перезапустите ядро и выполните ячейку настройки путей.

Пример подготовки и обучения:

```bash
uv run python src/recsys/prepare_two_tower_dataset.py \
  --input course_datasets/Health_and_Personal_Care.jsonl.gz \
  --metadata course_datasets/meta_Health_and_Personal_Care.jsonl.gz \
  --output course_datasets/recsys_hf_dataset

# Обучение запускается отдельно, когда вы готовы его выполнять.
uv run python src/recsys/train_two_twowers.py \
  --data-dir course_datasets/recsys_hf_dataset \
  --output-dir data/recsys_two_tower_model
```

У CLI `--data-dir` означает входной датасет (у подготовки WikiArt — выходные таблицы датасета). Модели из `src/train.py` и `src/register_model.py` по умолчанию пишутся в `$DATA_DIR/models`, независимо от `--data-dir`; `--model-path` задаёт явный путь.

## Docker

| Среда | Датасеты | Артефакты |
| --- | --- | --- |
| SageMaker training / Jupyter | `/opt/ml/course_datasets` | `/opt/ml/data` |
| Демонстрационный API / Streamlit | `/srv/course_datasets` | `/srv/data` |

`make run-sagemaker-train`, `make run-param-tuning`, `make run-model-register`, `make run-train`, `make run-service` и `make run-streamlit` передают оба каталога. Docker Compose задаёт соответствующие переменные для API и Jupyter. Для Jupyter дополнительно монтируется `memes/` в `/opt/ml/memes`, переменная `MEMES_DATASET_DIR` внутри контейнера указывает на этот путь.

## WikiArt и ArtSwipe

```bash
mkdir -p data/artworks
src/scraping/.venv/bin/python -u src/scraping/scrape_wikiart.py \
  --data-dir course_datasets/artworks \
  --cache-dir data/artworks \
  --artwork-download-workers 4 \
  >> data/artworks/wikiart_run.log 2>&1

make artworks-ui
```

API по умолчанию читает `course_datasets/artworks/06_artists_info.csv`, `06_content_db.csv.gz`, `06_tags_db.csv.gz`. `WIKIART_DATA_DIR` задаёт непосредственно каталог этих трёх таблиц. HTML-кэш остаётся в `data/artworks`, поэтому повторная команда продолжает работу с существующими страницами. [Подробная инструкция](scraping/scraping_docs/wikiart.md).

## Перенос существующей рабочей копии

Датасеты были перемещены, а не скопированы. Манифест локальной миграции находится в `data/dataset_migration_manifest.json`. Обратные символические ссылки из `data` не создавались: ошибочный старый путь должен быть исправлен явно.

Изображения мемов вынесены из `course_datasets/memes` в отдельный корневой каталог `memes/`; `embed.npy`, `file_index.pkl`, `dbscan_clusters.csv` хранятся в `data/memes`. Манифест этого переноса — `data/memes_root_migration.json`. `corpus_embeds_2.npy`, `pipelines-data`, `nltk_data`, модели и отчёты остались артефактами в `data`.

Публикации блогового сборщика, MHTML и его `events_log.jsonl` продолжают использовать отдельный `DATA_DIR` из [инструкции scraping](scraping/scraping_docs/README.md). Они служат состоянием работающего сервиса и не перемещались в учебные датасеты.

## Отдельная загрузка мемов

Обычные датасеты и изображения скачиваются независимо:

```bash
git lfs pull --include="course_datasets/**" --exclude=""
# Только для vol_04_deep_dive_12_image_embeddings.ipynb:
git lfs pull --include="memes/**" --exclude=""
```

Для выборочной загрузки при первом клонировании используйте `GIT_LFS_SKIP_SMUDGE=1 git clone ...`: обычное клонирование с активным LFS-фильтром может скачать оба набора автоматически. Для уже запущенного Jupyter в Docker пересоздайте контейнер после изменения mounts: `docker compose up -d --no-deps --force-recreate jupyter`.
