> Исправление протокола: `strict_first_seen_before_event_v1`. Старые архивы и
> метрики до этой правки допускали целевой товар отдельно и требуют пересчёта.
> Новый код никогда не добавляет цель в доступный каталог. Все evaluation-события
> сохраняются, недоступные цели дают ноль. Train-позитивы с недоступной целью
> исключаются и подсчитываются в конфиге запуска.

# Two-tower v2: pretrained-признаки и честное сравнение retrieval


## Новый эксперимент: residual v3

После неудачного v2 используйте `src/recsys/two_tower_residual_config.json`.
Это новый эксперимент, а не подтверждённое улучшение:

- пространство сохраняет размерность MiniLM (384);
- пользовательский профиль нормируется до применения residual-головы;
- выход: normalize(base + 0.1 × MLP(base)); последние слои обеих MLP изначально нулевые;
- epoch 0 точно воспроизводит frozen semantic baseline и сохраняется как checkpoint;
- более поздняя эпоха заменяет его только при строгом улучшении validation NDCG;
- penalty за cosine drift пользователя и товаров, коэффициент 1.0;
- learning rate 0.0001, dropout 0, 32 случайных негатива, hard mining выключен;
- encoder закреплён commit SHA предыдущего эксперимента, test выключен.

Защита checkpoint касается выбранного validation-критерия, не гарантирует
качество на test, продуктовый эффект или отсутствие падения других метрик.
Early stopping может вернуть best_epoch=0: тогда обучение не показало пользы.
В логах отдельно записываются ranking loss и semantic penalty.
`best.pt` получает format_version=3 и projection_architecture=residual;
для загрузки нужен `ResidualTwoTower`, а не класс проекций v2.

```bash
python src/recsys/prepare_two_tower_dataset.py \
  --dataset-dir course_datasets/recsys_hf_dataset_v2 \
  --training-config src/recsys/two_tower_residual_config.json \
  --embeddings-archive data/two_tower_results/recsys-two-tower-train-20261202-155531-21358baa.tar.gz \
  --cloud-bundle data/cloud/recsys-two-tower-residual-v3
```

При `--embeddings-archive` проверяются encoder commit, параметры текста, порядок
ID/названий, размер и нормировка векторов. В пакет копируются только frozen text
embeddings, не старые веса проекций. При pinned revision cache hit не требует
обращения к Hugging Face; поэтому новый запуск не должен скачивать encoder.
Если изменить revision/названия/длину текста, потребуется другой cache или загрузка
модели. `--smoke` проверяет новую архитектуру без обучения и загрузки encoder.

В облаке из распакованного каталога:

```bash
pip install -r requirements.txt
python run.py --smoke
python run.py --device cuda
```


## Что изменено после первого запуска

Первый вариант обучал словесные embeddings с нуля на 11 993 запросах и получил
6 попаданий в top-10 на 1000 validation-запросов. Новый эксперимент проверяет
другую гипотезу: замороженный pretrained-текстовый энкодер и небольшие обучаемые
проекции должны быть более подходящей отправной точкой для такого объёма истории.
Улучшение качества **не гарантируется** — его должен показать следующий запуск.

- MiniLM кодирует названия товаров, затем его веса заморожены.
- Пользовательская башня получает среднее pretrained-векторов товаров истории.
- Отдельные MLP проецируют пользователя и товар в 64-мерное нормированное пространство.
- Обучение: sampled-softmax cross-entropy, температура 0.07, 32 негатива на запрос.
- 16 негативов выбираются как наиболее близкие к профилю среди пула до 256
  случайных допустимых товаров, остальные — случайные из оставшегося пула.
  Это pool-based hard sampling, а не поиск самых трудных негативов всего каталога.
- Негативы строго раньше запроса по приближению first_seen, не содержат цель
  и ни одного товара из полной положительной истории. In-batch negatives нет:
  чужой позитив не становится автоматически негативом для другого пользователя.
- AdamW, dropout, clipping градиентов, early stopping по validation NDCG@10.

У случайного пула и трудных негативов всё ещё могут быть ложные негативы:
отсутствие наблюдавшегося взаимодействия не означает отказа пользователя.
Sampled-softmax не является полным softmax по каталогу и не даёт калиброванные
вероятности покупки. Сложные негативы изменяют распределение обучающих примеров.

## Подготовка данных

```bash
python src/recsys/prepare_two_tower_dataset.py \
  --input course_datasets/Health_and_Personal_Care.jsonl.gz \
  --metadata course_datasets/meta_Health_and_Personal_Care.jsonl.gz \
  --output course_datasets/recsys_hf_dataset_v2
```

Для v2 подготовьте новую версию: добавлена таблица полной train-популярности.
Исходный датасет и результаты первого запуска сохраняются. Сборщик не перезаписывает данные.
Датасет HF-compatible Parquet содержит configurations `interactions` и `catalog`:

```text
course_datasets/recsys_hf_dataset_v2/
  README.md
  manifest.json
  interactions/train.parquet
  interactions/validation.parquet
  interactions/test.parquet
  catalog/items.parquet
  catalog/train_popularity.parquet
```

По умолчанию min_rating=4, история до 20 товаров; повторная положительная пара
учитывается по первому времени. В train/validation/test используются глобальные
временные границы, одинаковые timestamps не пересекаются между splits. Запросы
без прошлой положительной истории не включаются. Полный объём исходных отзывов
обрабатывается без лимита, но это warm-history benchmark, а не все пользователи.
Подробный протокол и счётчики исключений — в карточке и manifest датасета.

Контекст validation/test может включать более ранние события этих периодов при
замороженной модели. Равновременные и будущие события в историю не входят.
Каталог использует первую положительную оценку как приближение даты доступности;
цель не получает исключений из правила `first_seen < timestamp`. Недоступные
цели остаются нулевыми исходами в оценке, а из supervised train такие запросы
исключаются со счётчиком в выходном config. Названия
взяты из снимка метаданных без исторических версий. Это ограничения point-in-time
интерпретации, а не подтверждённая историческая доступность реального магазина.

## Конфиг и запуск

Рекомендуемый конфиг: `src/recsys/two_tower_config.json`. CLI явно заданными
флагами переопределяет значения JSON. Неизвестные ключи конфига отклоняются.

```bash
python src/recsys/train_two_twowers.py \
  --config src/recsys/two_tower_config.json --device cuda
```

Без `--config` сохранён старый backend `legacy` для совместимости с первым
экспериментом. Для v2 всегда передавайте конфиг либо соответствующие параметры.
Пример быстрого структурного smoke-теста **без обучения и скачивания MiniLM**:

```bash
python src/recsys/train_two_twowers.py \
  --config src/recsys/two_tower_config.json --smoke
```

Smoke использует синтетические текстовые векторы, проверяет реальные данные,
сэмплирование и forward. Он не проверяет сетевую загрузку pretrained-модели.
При настоящем запуске модель скачивается из Hugging Face; нужен доступ в интернет.
Никакой `trust_remote_code` не включается. Revision `main` сначала разрешается
в конкретный commit SHA, который фиксируется в выходном конфиге и cache key.
Для повторения можно задать полученный SHA через `--encoder-revision`.

Замороженные признаки кэшируются по encoder ID, commit, максимальной длине и
упорядоченному каталогу ID/названий. `text_embeddings.npy` сохраняется также в
артефактах запуска, поэтому его можно использовать для inference без повторного
вычисления признаков текущего каталога. Для новых товаров нужны тот же encoder,
revision и настройки truncation. В production версионируйте каталог и все артефакты.

## Validation и бейзлайны

По умолчанию `eval_max_queries=0`: **все 2954 validation-запроса**, не 1000.
`--eval-max-queries 1000` включает фиксированную подвыборку одинаковую между эпохами.
Обучение всегда использует все train-примеры. Для каждого запроса выполняется
точный поиск по всему допустимому каталогу, с исключением просмотренного.

На одинаковых запросах и кандидатах сравниваются:

1. `popular_train`: число уникальных положительных user–item событий,
   из полного train-периода, включая пользователей без обучающих запросов;
   таблица `train_popularity.parquet` не использует validation/test-события;
2. `frozen_semantic_mean`: cosine similarity среднего pretrained-вектора истории
   и вектора товара, **без обучения проекций**;
3. `two_tower`: скалярное произведение обученных проекций.

Один следующий положительный товар на запрос. Recall@K и NDCG@K усредняются
по запросам; активные пользователи могут влиять сильнее. Записываются попадания,
число запросов, размер кандидатного каталога и ожидаемый recall случайной выдачи.
Короткие и пустые каталоги не исключаются из знаменателя; возвращается до K
товаров. Записываются target_unavailable_queries и catalog_target_coverage.

Срезы:

- `warm_item`: первая положительная оценка целевого товара до train cutoff;
- `cold_item`: первая оценка на cutoff или позже;
- `history_1`, `history_2_3`, `history_4_plus` — по длине входной истории.

Это определение warm/cold основано на наличии товара в train-периоде,
а не на наличии товара среди положительных обучающих целей. Для пустого среза
метрики равны null с queries=0. Порядок при равных score детерминирован индексом
каталога. Бейзлайн популярности не персонализирован и слаб для cold-item-среза.

Выбор эпохи — по общему validation NDCG@K. Если two-tower не выигрывает у frozen
semantic baseline, обученные проекции не показали пользы в этом эксперименте.
Метрики малого среза интерпретируйте вместе с количеством попаданий; доверительные
интервалы и повторения seed нужны для устойчивых выводов, но пока не автоматизированы.

Test по умолчанию **не читается и не оценивается**. `--evaluate-test` запускает
полную финальную оценку test после выбора эпохи; не используйте её при подборе
гиперпараметров. Известные результаты CatBoost по sampled-парам нельзя напрямую
сопоставлять с retrieval по полному каталогу.

## Облачный пакет

```bash
python src/recsys/prepare_two_tower_dataset.py \
  --dataset-dir course_datasets/recsys_hf_dataset_v2 \
  --training-config src/recsys/two_tower_config.json \
  --cloud-bundle data/cloud/recsys-two-tower-pretrained-v2
```

Новый каталог и соседний `.tar.gz` содержат только выбранные Parquet, manifests,
код, зависимости, `training_config.json` и README. Старые `best.pt`, логи, архивы,
`.env`, ключи и сырые отзывы не копируются. SHA-256 полезной нагрузки и конфига
находятся в `bundle_manifest.json`. Dataset-card user IDs остаются псевдонимами,
не гарантированно анонимными данными. Сборка не загружает пакет и не запускает обучение.

В облаке установите PyTorch под CUDA вашей машины по https://pytorch.org/get-started/locally/,
затем выполните из распакованного каталога:

```bash
pip install -r requirements.txt
python run.py --smoke
python run.py --device cuda
```

Все настройки доступны в `training_config.json`. Результаты — `data/two_tower_v2`.
При повторном запуске задайте новый `--output-dir`; существующий не перезаписывается.

## Артефакты v2

- `config.json`: эффективные настройки, encoder commit, fingerprint датасета;
- `baselines.json`: validation двух бейзлайнов до обучения;
- `metrics.jsonl`: sampled-softmax loss и retrieval по эпохам, включая срезы;
- `best_validation.json`: метрики выбранной эпохи;
- `best.pt`: веса проекций и параметры архитектуры, format_version=2;
- `summary.json`: лучшая эпоха, сравнение с frozen baseline, опциональный test;
- `item_embeddings.npy`, `text_embeddings.npy`, `item_ids.json`: представления каталога.

Формат v2 не совместим с загрузчиком legacy `best.pt` без проверки версии.
Для новой пользовательской истории усредняйте pretrained-векторы её доступных
товаров, затем применяйте пользовательскую проекцию выбранного checkpoint.

Документация: [SentenceTransformer](https://www.sbert.net/docs/package_reference/sentence_transformer/SentenceTransformer.html),
[MiniLM model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2).
