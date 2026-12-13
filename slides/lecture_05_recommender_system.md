# Рекомендательные системы

[![Recommender Systems](http://img.youtube.com/vi/fEbwRMnviqA/0.jpg)](http://www.youtube.com/watch?v=fEbwRMnviqA "Recommender Systems")

## Ноутбуки и порядок практики

| Шаг | Ноутбук | Что разбираем |
| --- | --- | --- |
| 1 | [Основы рекомендаций: KNN, скрытые факторы и метрики](../jupyter_notebooks/vol_03_sys_design_01_recommendation_system.ipynb) | Матрица взаимодействий, соседство по истории просмотров, SVD и оценка рекомендаций |
| 2 | [Домашняя работа: KNN, item-to-item и ALS](../jupyter_notebooks/vol_03_sys_design_01_recommendation_system_hw.ipynb) | Самостоятельное обучение рекомендателей и расчёт precision, recall, precision@5 |
| 3 | [Коллаборативные рекомендации и бейзлайны](../jupyter_notebooks/vol_03_sys_design_02_recommendation_system_collaborative.ipynb) | CSR-матрица, ALS, случайные и популярные рекомендации, сравнение на отложенной истории |
| 4 | [Рекомендации в e-commerce: признаки, retrieval и ranking](../jupyter_notebooks/vol_03_sys_design_03_recommendation_system_ecom.ipynb) | TF-IDF, модель релевантности, поиск кандидатов через ZincSearch и RAG; обсуждение финального ранжирования |

Дополнительно: [Colab-версия вводного ноутбука](https://drive.google.com/file/d/1z8K06ZiYKPFhOgNkPZX5eCiM7jGvzN-n/view?usp=sharing).

[slides](https://docs.google.com/presentation/d/1_pbTCGMs1Vfnoqe2GroLUnvKFE5uPKI_x87OVdXHH_I/edit?usp=sharing)

## План лекции и таймкоды

Конспект составлен по записи длительностью **1 ч 5 мин 31 с** и приложенному плану глав. Таймкоды относятся к записи. Уточнения к формулам и демонстрационному коду приведены отдельно от пересказа; Python-файлы и вычислительные ячейки ноутбука здесь не изменяются.

| Начало | Раздел |
| --- | --- |
| 00:00 | Вступление и план лекции |
| 01:51 | Зачем нужны рекомендательные системы |
| 06:18 | Персональные рекомендации и похожие товары |
| 08:16 | Коллаборативная и контентная фильтрация |
| 14:11 | Бизнес-цели и выбор обратной связи |
| 16:52 | Практика: просмотры и модель kNN |
| 21:01 | Разреженная матрица «пользователь — контент» |
| 27:15 | Разбиение данных для обучения и проверки |
| 30:09 | Рекомендации ближайших соседей |
| 36:00 | Матричная факторизация |
| 42:40 | Продуктовые метрики и RMSE |
| 45:47 | Метрики ранжирования и top-K |
| 48:51 | Разнообразие и продвижение новинок |
| 51:08 | Архитектура: от данных до выдачи |
| 58:28 | Переход к бандитам и холодному старту — [отдельная лекция](lecture_03_multi_armed_bandits.md#от-рекомендаций-к-бандитам-5828--10531) |

После занятия вы сможете сформулировать цель рекомендаций, подготовить матрицу взаимодействий, объяснить kNN и скрытые факторы, выбрать способ проверки и проследить путь от исторических данных до ответа API.

---

## 1. Зачем нужны рекомендации `[01:51 – 06:18]`

Рекомендательная система — сервис, который помогает выбрать небольшое число подходящих объектов из большого каталога. Объектом, или **item**, может быть фильм, ресторан, товар, художник или музыкальная композиция.

Пользователь не может просмотреть весь каталог. Система использует его историю и текущий контекст, чтобы сформировать короткую выдачу. Поэтому рекомендации — прежде всего задача **отбора и ранжирования**, а не название одного алгоритма.

Вход системы — пользователь, каталог и контекст запроса. Выход — упорядоченный список доступных объектов. Контекст включает, например, страну, устройство, текущую карточку товара и недавние действия.

```mermaid
flowchart LR
    U["Пользователь и история"] --> C["Отбор кандидатов"]
    I["Доступный каталог"] --> C
    X["Контекст запроса"] --> C
    C --> R["Ранжирование по целевой полезности"]
    R --> F["Ограничения и бизнес-правила"]
    F --> T["Короткая выдача top-K"]
```

Необходимо сначала определить полезное действие, а затем выбирать модель. Предсказание клика не тождественно покупке, а длительный просмотр не всегда означает удовлетворённость.

## 2. Персональная выдача и item-to-item `[06:18 – 08:16]`

| Сценарий | Что получает рекомендатель | Пример |
| --- | --- | --- |
| Content-to-user | Пользователя, его историю и контекст | «Вам может понравиться» |
| Content-to-content / item-to-item | Текущий объект и, возможно, контекст | «Похожие фильмы», «С этим покупают» |

**Похожие и дополняющие товары — разные отношения.** Два телефона могут заменять друг друга, а телефон и чехол — дополнять. Факт совместной покупки не означает сходства по характеристикам.

Сценарий интерфейса не задаёт алгоритм: item-to-item можно построить как по описаниям товаров, так и по совместным взаимодействиям пользователей.

## 3. Семейства рекомендательных моделей `[08:16 – 14:11]`

### Коллаборативная фильтрация

Модель использует связи в истории взаимодействий. Если пользователи X и Z смотрели много одинаковых фильмов, фильм из истории X может стать кандидатом для Z.

Основная единица данных — тройка **(user, item, feedback)**. Пользователь и объект задают пару, а feedback описывает взаимодействие: факт просмотра, длительность, лайк или оценку.

Отсутствие взаимодействия обычно означает **неизвестное предпочтение**, а не подтверждённый отказ. Пользователь мог не увидеть объект. Это особенно важно при работе с неявной обратной связью.

### Контентная фильтрация

Контентная модель сравнивает свойства объектов: жанры, актёров, описания, теги или эмбеддинги изображений. Профиль пользователя можно получить из признаков понравившихся ему объектов.

Такой подход способен рекомендовать новый объект с заполненными признаками, даже если у него ещё нет взаимодействий. Но для персонализации нового пользователя всё равно нужен начальный сигнал или fallback.

### Гибридные и нейросетевые модели

Гибридная система объединяет историю взаимодействий, свойства объектов и контекст. Нейросети — способ построения представлений и моделей, а не взаимоисключающая альтернатива коллаборативному или контентному подходу: нейросетевая модель может использовать оба источника.

## 4. От бизнес-цели к сигналу `[14:11 – 16:52]`

Выбор feedback определяет, какое поведение модель будет воспроизводить. Например, оптимизация начала просмотра и оптимизация покупки подписки могут приводить к разным выдачам.

| Цель | Возможный сигнал | Ограничение |
| --- | --- | --- |
| Помочь выбрать фильм | Начало содержательного просмотра | Короткий случайный запуск не равен интересу |
| Повысить вовлечённость | Досмотр, возврат пользователя | Нужно учитывать длину фильма и сессии |
| Повысить выручку | Покупка или продление подписки | Показ дорогого контента сам по себе не доказывает рост выручки |
| Уменьшить отток | Удержание на выбранном горизонте | Результат наблюдается с задержкой |

Вместе с основной метрикой определите ограничения: жалобы, задержку ответа, доступность контента и допустимую долю коммерческого продвижения. Причинное влияние новой выдачи проверяется экспериментом; рост доли платных объектов в рекомендациях не заменяет проверку выручки.

## 5. Практика: подготовка истории просмотров `[16:52 – 21:01]`

Во [вводном ноутбуке](../jupyter_notebooks/vol_03_sys_design_01_recommendation_system.ipynb) используются `content_views.csv.gz` и `content_description.csv.gz`.

Первая таблица содержит пользователя, контент, длительность и время просмотра, платформу. Вторая описывает объекты каталога. До обучения проверьте пропуски, повторные события, временные границы и смысл длительности просмотра.

Один пользователь может несколько раз посмотреть один фильм. Для матрицы требуется правило агрегации:

- бинарный признак — было хотя бы одно взаимодействие;
- число событий — сколько раз пользователь возвращался;
- суммарная или максимальная длительность — другой сигнал интереса.

Выбор зависит от задачи. Повторный просмотр мультфильма может быть полезным сигналом, но технические дубликаты событий не должны искусственно увеличивать интерес.

**Особенность ноутбука:** при создании CSR передаются единицы для каждой строки событий. Повторяющиеся пары суммируются конструктором, поэтому значения матрицы могут быть больше единицы. Для бинарной постановки после агрегации нужно явно привести ненулевые значения к 1.

## 6. Матрица «пользователь — контент» `[21:01 – 27:15]`

Строка матрицы соответствует пользователю, столбец — объекту. В ячейке находится выбранная мера взаимодействия. Реальные идентификаторы преобразуются в плотные индексы двумя независимыми кодировщиками: для пользователей и для контента.

Сохраните обратное отображение: индекс столбца модели нужно превратить в настоящий `content_id` перед ответом API. Эти отображения должны соответствовать версии модели.

У большинства пользователей есть взаимодействия лишь с небольшой частью каталога. Поэтому матрицу удобно хранить в **CSR — Compressed Sparse Row**: значения ненулевых элементов, их столбцы и указатели начала строк.

$$
\mathrm{density} = \frac{\mathrm{nnz}}{N_{users} N_{items}}, \qquad
\mathrm{sparsity} = 1 - \mathrm{density}.
$$

Здесь `nnz` — число ненулевых ячеек после агрегации. В записи и выводе ноутбука доля заполненных ячеек названа sparsity; строго это **плотность**. Число исходных событий тоже может отличаться от `nnz`, если пары повторяются.

## 7. Как отделить обучение от проверки `[27:15 – 30:09]`

В ноутбуке делятся индексы строк матрицы — то есть **пользователи**, а не события. kNN запоминает пользователей из train и ищет среди них соседей для другого пользователя по его доступной истории.

Это не проверка полностью холодного пользователя: на вход поиска уже подаётся его вектор взаимодействий. У полностью нового пользователя этот вектор пуст, и нужен другой способ начать выдачу.

Для проверки будущих рекомендаций полезно разделить историю по времени:

```mermaid
flowchart LR
    E["События до момента T"] --> H["Доступная история и обучение"]
    H --> R["Рекомендации на момент T"]
    F["События после T"] --> G["Отложенные релевантные объекты"]
    R --> Q["Сравнение top-K с будущими событиями"]
    G --> Q
```

Каталог, признаки и популярность тоже должны быть доступны на момент T. Подбор параметров проводится на validation; test оставляют для финальной оценки. Можно удерживать последние события каждого пользователя, но нужно проверить, не попало ли в признаки будущее относительно соответствующего запроса.

## 8. Рекомендации ближайших соседей `[30:09 – 36:00]`

User-based kNN получает вектор истории, находит похожих пользователей и собирает кандидатов из их взаимодействий. Уже просмотренные объекты исключаются, если сценарий не предполагает повторных рекомендаций.

В ноутбуке используется cosine distance и `algorithm='brute'`. Полный перебор задаёт способ поиска, а не обучает более точную модель предпочтений. Основная работа переносится на запрос: нужно сравнить историю с сохранёнными векторами.

Практический порядок: найти соседей → восстановить их глобальные индексы → агрегировать голоса за объекты → удалить запрещённые и просмотренные → отсортировать → выбрать top-K.

### Что исправить при самостоятельном разборе ноутбука

| Место | Проблема | Как исправить |
| --- | --- | --- |
| `make_recs()` | Используются глобальные `model_knn` и `random_user_history` | Использовать `self.knn_model` и аргумент `user_history` |
| Индексы соседей | Поиск обучен на `user_item[train_ids]`, но индексы применяются ко всей матрице | Читать строки train-матрицы либо переводить через `train_ids[neighbors]` |
| Кандидаты | Первые ненулевые столбцы выбираются до осмысленного ранжирования | Считать score по соседям и сортировать кандидатов по нему |
| «Успешные рекомендации» | Пересечение с входной историей не измеряет будущую полезность | Сравнивать итоговую выдачу с отдельной отложенной историей |

Это учебный пример механики поиска соседей. Число пересечений в его текущем выводе нельзя считать подтверждённым качеством рекомендательной системы.

## 9. Скрытые факторы и матричная факторизация `[36:00 – 42:40]`

Вместо длинного вектора взаимодействий каждому пользователю и объекту можно сопоставить короткий вектор размерности f. Матрица взаимодействий приближается произведением двух матриц:

$$
R \approx P Q^T, \qquad \hat r_{ui} = p_u^T q_i.
$$

Строка P — вектор пользователя, строка Q — вектор объекта. Скалярное произведение даёт score для ранжирования; без дополнительной модели оно не является вероятностью просмотра.

В ноутбуке `scipy.sparse.linalg.svds` строит усечённое SVD. Корень сингулярных значений распределяется между пользовательскими и предметными факторами. Полученное приближение удобно для демонстрации идеи, но оно не решает автоматически проблему неизвестных предпочтений за нулями.

| Подход | Что важно различать |
| --- | --- |
| SVD | Алгебраическое низкоранговое приближение матрицы |
| ALS | Способ попеременной оптимизации; для implicit feedback задаются предпочтения и веса уверенности |
| BPR | Попарная цель ранжирования: наблюдавшийся объект должен получать score выше выбранного ненаблюдавшегося |

Это не три одинаковых метода с разными названиями. Сравнивать их нужно по одной процедуре оценки и с популярным бейзлайном. В текущем ноутбуке SVD считается по всей матрице: это демонстрация разложения, а не независимая оценка на отложенных событиях.

При формировании top-K сначала маскируйте просмотренное и недоступное, затем выбирайте K лучших. Если сначала взять 20 объектов и только потом фильтровать, итоговый список может оказаться короче нужного.

## 10. Как измерять результат `[42:40 – 48:51]`

### Продуктовые метрики и RMSE

Offline-метрики помогают сравнивать модели на истории, а продуктовые показывают поведение реальных пользователей: конверсию, покупки, удержание. Offline-рост сам по себе не доказывает улучшение бизнеса; для причинной проверки обычно проводят A/B-тест.

RMSE полезна, когда требуется прогноз численной оценки, но не измеряет качество порядка top-K. Модель с меньшей ошибкой рейтинга не обязательно лучше поднимает нужные объекты на первые позиции.

### Precision@K и Recall@K

Пусть в пяти рекомендациях два объекта оказались релевантными, а всего в отложенной истории пользователя три релевантных объекта. Тогда precision@5 = 2/5, recall@5 = 2/3.

$$
\mathrm{Precision@K} = \frac{\sum_{j=1}^{K} rel_j}{K}, \qquad
\mathrm{Recall@K} = \frac{\sum_{j=1}^{K} rel_j}{\lvert G_u \rvert}.
$$

Здесь `rel_j` равно 1 для релевантного объекта на позиции j, а G — множество отложенных релевантных объектов. Рекомендации должны быть уникальными. Для пользователей без отложенных положительных событий правило расчёта recall задают отдельно.

### Порядок: AP@K, MRR и NDCG

На телефоне пользователь может увидеть лишь первые несколько карточек. Поэтому важно не только угадать объекты, но и поднять их выше.

**Уточнение к записи:** выражение с суммой обратных позиций релевантных объектов не является стандартной AP. Для AP учитывается precision на каждой релевантной позиции:

$$
\mathrm{AP@K} = \frac{\sum_{j=1}^{K}\mathrm{Precision@j} \cdot rel_j}{\min(K,\lvert G_u\rvert)}.
$$

Например, при релевантных позициях 2 и 3 и трёх релевантных объектах в отложенной истории AP@5 = (1/2 + 2/3)/3 = 7/18. Позиции берутся в **рекомендованной выдаче**, а не в хронологическом списке фактических просмотров. MAP@K усредняет AP@K по пользователям; существуют и другие соглашения о нормировке, поэтому выбранное определение фиксируют в эксперименте.

MRR учитывает обратную позицию первого релевантного результата; NDCG — дисконтированную полезность всего списка относительно идеального порядка и может учитывать градации релевантности.

Для каждой метрики фиксируйте K, фильтры каталога, состав пользователей и способ получения негативных примеров. Оценки по всему каталогу и по маленькой случайной выборке кандидатов напрямую несопоставимы.

## 11. Разнообразие, новизна и ограничения `[48:51 – 51:08]`

| Свойство | Что проверять |
| --- | --- |
| Diversity | Насколько объекты внутри списка различаются по выбранным свойствам |
| Catalog coverage | Какую долю доступного каталога система рекомендует на наборе запросов |
| Novelty | Насколько выдача содержит неизвестные или непопулярные для аудитории объекты |
| Freshness | Долю недавно появившихся объектов; это отдельное свойство, не полное определение novelty |
| Serendipity | Полезные и при этом неожиданные рекомендации относительно явно заданного бейзлайна |

Продвижение новинок помогает собрать начальную обратную связь, но не должно сводиться к бесконтрольному вытеснению релевантного контента. Ограничения и коммерческие корректировки нужно оценивать вместе с основной продуктовой целью.

## 12. Архитектура полного цикла `[51:08 – 58:28]`

На схеме показан пример архитектуры из записи. Это проектный пример, а не описание уже развёрнутого в этом репозитории стека Dagster, ClickHouse и Redis.

![Архитектура рекомендательной системы: offline-подготовка и online-serving](../jupyter_notebooks/img/recsys_production.png)

[Редактируемый исходник Excalidraw](../jupyter_notebooks/img/recsys_production.excalidraw) · [Векторная версия SVG](../jupyter_notebooks/img/recsys_production.svg).

### Offline: история, обучение и пакетные рекомендации

1. **ClickHouse** хранит события и отчётные данные.
2. **Dagster ETL** готовит данные, а **S3** сохраняет дневные партиции истории. Расписание и зависимости задаёт оркестратор; обработку таблиц может выполнять Polars.
3. **Dagster train** читает доступную историю, обучает модель и сохраняет артефакт. Данные и модель логически разделены, даже если физически используют один S3 bucket.
4. **Batch-процесс** строит готовые рекомендации и обновляет Redis. RabbitMQ на исходной схеме — отдельный канал доставки пакетных результатов.

Историю следует сохранять и для воспроизведения, а не только для следующего обучения. Неудачные эксперименты также полезно регистрировать: **сохранение артефакта и допуск к выпуску — разные действия**. Публикацию в serving проводят после проверок качества, схемы данных и эксплуатационных ограничений.

### Online: быстрые данные и ответ пользователю

FastAPI принимает запрос, читает из Redis подготовленные признаки, контекст и/или готовые рекомендации. Если используется online scoring, API загружает согласованную версию модели и рассчитывает score в момент запроса. Если рекомендации уже посчитаны пакетно, запрос может обслуживаться без запуска модели.

Redis в этой схеме — быстрое хранилище подготовленных данных. Само его наличие не означает полноценного feature store. Нужны правила обновления, версии, TTL и поведение при отсутствии данных.

**Что уточнено при перерисовке:** добавлены явное чтение Redis predictions в API и обратный ответ клиенту; Grafana обозначена как визуализация метрик из источника мониторинга, а не самостоятельная база метрик. Потоки данных и артефактов модели различаются цветом.

### Проверки перед выпуском

Новая версия должна проходить offline-проверку, тест загрузки артефакта и проверку совместимости признаков. В эксплуатации отслеживают задержки, ошибки, свежесть данных и продуктовые результаты. Для неизвестного пользователя, пустой выдачи или недоступного хранилища нужен fallback, например доступное популярное из текущего каталога.

См. также [MLOps](lecture_09_mlops_intro.md) и [MLflow и Hyperopt](lecture_10_vol_01_mlflow_hyperopt.md).

## 13. Продолжение: бандиты и холодный старт `[58:28 – 1:05:31]`

Заключительная часть записи посвящена выбору показов при недостатке истории и быстром обновлении каталога. Она перенесена в [лекцию о многоруких бандитах](lecture_03_multi_armed_bandits.md#от-рекомендаций-к-бандитам-5828--10531): там разобраны исследование, использование опыта, сбор наград и sampler ArtSwipe.

## Самопроверка и порядок самостоятельной работы

1. Определите целевое действие и ограничения для выбранного сервиса.
2. Подготовьте взаимодействия и объясните правило агрегации повторных пар.
3. Постройте популярный бейзлайн, затем kNN и факторизацию.
4. Исправьте перечисленные ошибки kNN и отделите входную историю от будущих событий.
5. Сравните precision@K, recall@K и MAP@K при одинаковом разбиении.
6. Проследите по архитектуре, какие версии данных, кодировщиков и модели нужны для одного ответа API.

Проверьте себя: почему отсутствие просмотра не равно дизлайку? Что произойдёт с новым объектом без взаимодействий? Почему более высокий offline-score не гарантирует роста выручки? Как изменится путь запроса при переходе от batch-рекомендаций к online scoring?

---

## Artworks recsys

**ArtSwipe** — демо контентной рекомендательной системы на данных WikiArt. Интерфейс показывает работы художника, предлагает похожих авторов и позволяет ставить лайки и дизлайки.

Готовый датасет метаданных произведений опубликован на Hugging Face: [aleksandr-dzhumurat/wikiart-metadata](https://huggingface.co/datasets/aleksandr-dzhumurat/wikiart-metadata) (~186k картин со стилями, жанрами и ссылками на изображения).

Здесь похожесть определяется метаданными художников — направлениями и областями деятельности, а не сходством изображений. Сравните этот подход с рекомендациями по истории взаимодействий в [ноутбуке о коллаборативной фильтрации](../jupyter_notebooks/vol_03_sys_design_02_recommendation_system_collaborative.ipynb) и текстовыми признаками в [e-commerce-практике](../jupyter_notebooks/vol_03_sys_design_03_recommendation_system_ecom.ipynb).

### Скачать данные WikiArt

Все команды выполняются из корня репозитория. Если `.venv` ещё нет, создайте окружение командой `uv venv --python 3.11`. Затем установите зависимости для загрузки и запуска демо:

```sh
uv pip install --python .venv/bin/python requests beautifulsoup4 'pandas>=2.0' \
  tqdm scikit-learn fastapi uvicorn 'streamlit>=1.49'
```

Для первого запуска достаточно собрать по одной работе на художника в отдельный каталог:

```sh
.venv/bin/python -u src/scraping/scrape_wikiart.py \
  --data-dir course_datasets/artworks-demo --cache-dir data/artworks-demo --artworks-per-artist 1
```

Для **полной выгрузки** запустите скрипт без ограничения по числу работ. Полная загрузка может занять несколько часов. При повторном запуске с теми же `--data-dir` и `--cache-dir` скрипт использует уже скачанные страницы.

```sh
.venv/bin/python -u src/scraping/scrape_wikiart.py \
  --data-dir course_datasets/artworks --cache-dir data/artworks --artwork-download-workers 8
```

Если у вас уже есть готовая выгрузка, скачивать заново не нужно. Для запуска UI достаточно положить три файла в один каталог: `06_artists_info.csv`, `06_content_db.csv.gz` и `06_tags_db.csv.gz`. При самостоятельном сборе они готовы после этапа 4; ждать извлечения JSON-описаний не нужно. Сами изображения скрипт не скачивает — интерфейс показывает их по ссылкам WikiArt.

### Запустить UI

Если готовая выгрузка лежит в `course_datasets/artworks`, запустите из корня репозитория:

```sh
make artworks-ui WIKIART_DATA_DIR=course_datasets/artworks
```

Если вы собрали пробную выгрузку в `course_datasets/artworks-demo`, укажите этот каталог вместо `course_datasets/artworks`. Запускайте UI после завершения этапа 4.

Команда запускает FastAPI и Streamlit. Откройте **[http://127.0.0.1:8501](http://127.0.0.1:8501)**, введите имя и нажмите **Start exploring**. Это имя демопрофиля, а не защищённая авторизация.

* **Like & next** — сохранить лайк художнику и перейти к следующему.
* **Not for me** — сохранить дизлайк и перейти к следующему.
* **Next artist →** — пропустить художника без оценки.
* **Continue the discovery** — похожие художники по метаданным текущего автора; similarity не является вероятностью лайка.

Оценка относится к художнику целиком, а не к отдельной работе. Лайки участвуют в выборе тегов для следующего показа; дизлайки сохраняются как события, но текущий sampler не исключает по ним художников. Счётчики в интерфейсе отражают только текущую сессию. Чтобы остановить оба процесса, нажмите `Ctrl+C` в терминале.

Подробнее:
* [Этапы и результаты выгрузки WikiArt](../src/scraping/README.md#wikiart-dataset)
* [Датасет WikiArt на Hugging Face](https://huggingface.co/datasets/aleksandr-dzhumurat/wikiart-metadata)

### Как рекомендации связаны с интерфейсом

В демо работают два разных механизма. Один отвечает на вопрос «кто похож на текущего художника?», другой — «кого показать следующим этому пользователю?».

| Сценарий | API | Метод | Где используется |
| --- | --- | --- | --- |
| Похожие на текущего художника | `GET /recommend/{item_id}` | [`ArtistsDB.recommend`](../src/recsys/content_api.py#L91) | Блок **Continue the discovery**, [`render_recommendations`](../src/recsys/artworks_streamlit_app.py#L196) |
| Следующий показ с учётом истории | `POST /sample` | [`ArtistsDB.sample_content`](../src/recsys/content_api.py#L108) | Первая карточка, **Next artist →** и показ после оценки; [`next_artist`](../src/recsys/artworks_streamlit_app.py#L81) |

#### Похожие художники: item-to-item

При загрузке каталога [`_artist_tags`](../src/recsys/content_api.py#L19) собирает направления и области деятельности художника. Направления повторяются трижды, увеличивая их частоту в представлении; это не означает, что итоговый similarity умножается на три. Затем [`ArtistsDB.init_db`](../src/recsys/content_api.py#L62) строит TF-IDF-векторы тегов.

Для выбранного художника `recommend(content_id, num_recs=10)`:

1. Берёт его вектор из матрицы каталога.
2. Считает cosine similarity с векторами всех художников.
3. Сортирует результаты, исключает самого художника и возвращает первые `num_recs`.

В ответе — `artist_name`, `artist_url` и `score`. Изображения здесь не сравниваются; score не является вероятностью лайка. Метод не получает пользователя, поэтому для одного художника при неизменном каталоге список одинаков для всех.

Маршрут [`GET /recommend/{item_id}`](../src/recsys/content_api.py#L240) вызывает метод с числом рекомендаций по умолчанию — 10; query-параметр для изменения этого числа сейчас не объявлен. Интерфейс получает `recs`, выводит шесть карточек и прячет остальные в раскрывающийся блок. Сам `item_id` в результате рекомендаций пока не возвращается, поэтому карточки ведут на WikiArt, а не открывают автора внутри приложения.

#### Следующая карточка и обратная связь

Выбор следующего художника через `POST /sample`, влияние лайков и ограничения sampler разобраны в [практикуме о многоруких бандитах](lecture_03_multi_armed_bandits.md#artswipe-сэмплинг-и-обратная-связь). Там же находится схема обработки событий `POST /action` и следующего показа. Блок **Continue the discovery** остаётся item-to-item рекомендацией по текущему художнику.

#### Что нужно для отдельного блока Recommended for you

Готового метода персонального top-K и соответствующего маршрута сейчас нет. Переименование блока похожих авторов не сделает его персональным: его запрос по-прежнему содержит только художника.

В качестве следующего упражнения можно добавить отдельную цепочку:

1. Получить историю пользователя и векторы лайкнутых художников по `content_id`.
2. Собрать профиль пользователя, например усреднением этих векторов. Отдельно определить, как использовать дизлайки.
3. Ранжировать каталог по сходству с профилем и исключить уже оценённых художников. Чтобы исключать также пропущенные показы, сначала нужно начать их записывать.
4. Для пользователя без лайков или без содержательного профиля определить fallback, например случайную подборку из каталога.
5. Вернуть top-K с `item_id`, именем, ссылкой и score, а при необходимости с превью. Подключить новый запрос к отдельному UI-блоку **Recommended for you**.

Это план расширения, а не описание существующего API. `GET /recommend/{item_id}` при таком расширении остаётся самостоятельной item-to-item рекомендацией.

# Балансировка бизнес-целей в ML: User Clicks vs High-Commission Orders



[Проблема](https://www.linkedin.com/posts/hoang-van-hao_machinelearning-mlengineer-mlsystemdesign-activity-7399437308841750528-N8AI)

**Product:** максимизировать User Clicks  
**Sales:** максимизировать High-Commission Orders

**Типичное (неправильное) решение:** объединить цели в одну Loss Function

---

## ❌ Почему это плохо

Наивный подход

$$
\text{Loss} = \alpha \cdot \text{LogLoss(Click)} + \beta \cdot \text{MSE(Profit)}
$$

**Проблемы:**

1. Бизнес-логика зашита в веса модели
2. Изменение приоритетов = переобучение модели
3. Невозможно быстро реагировать на события (Black Friday)

**Пример:** VP Sales просит на 6 часов поднять маржу на 10%

Нужно:
- Переобучить модель с новыми α/β
- Ревалидировать метрики
- Canary deploy

⏱️ **3 дня** на **3-часовую** задачу

---

## ✅ Правильное решение: Decoupled Objective Protocol

Принцип разделения

**Relevance** (что хочет пользователь) — физика → модель  
**Priority** (что хочет компания) — бизнес → serving layer

### Архитектура

1. **Model A (Brain):** обучается только на P(Click) или P(Conversion)
   - Не знает ничего про деньги
   - Стабильная, не требует частого переобучения

2. **Signal (Context):** Commission_Rate из feature store

3. **Fusion:** объединение на этапе ранжирования

$$
\text{Final Score} = w_1 \cdot \text{Model Prediction} + w_2 \cdot \text{Commission Normalized}
$$

---

## Преимущества

| Задача | Наивный подход | Decoupled подход |
|--------|----------------|------------------|
| Изменить баланс | Переобучить модель (3 дня) | Изменить config (минуты) |
| A/B тест приоритетов | Несколько моделей | Один config параметр |
| Rollback | Откат модели | Откат config |


---

## Ключевой инсайт

> "Мы не используем ML для обучения trade-off.  
> Мы используем ML для обучения вероятностей,  
> а trade-off определяем динамически в runtime."

---

## Правило для продакшена

Не запекайте бизнес-логику в веса модели.

**Coupling = inflexibility**

Модель должна решать:
- ✅ Что пользователь хочет кликнуть
- ✅ Какова вероятность конверсии

Serving layer должен решать:
- ✅ Как балансировать цели компании
- ✅ Как реагировать на рыночные события

# Metrics

Практика расчёта метрик: [вводный ноутбук, раздел «Метрики рекомендательных систем»](../jupyter_notebooks/vol_03_sys_design_01_recommendation_system.ipynb) и [домашняя работа, задача 4](../jupyter_notebooks/vol_03_sys_design_01_recommendation_system_hw.ipynb). Пример сравнения качества случайного, популярного и персонального рекомендателя — в [ноутбуке по коллаборативным рекомендациям](../jupyter_notebooks/vol_03_sys_design_02_recommendation_system_collaborative.ipynb).

[Evaluating Recommendation Systems](https://tzin.bgu.ac.il/~shanigu/Publications/EvaluationMetrics.17.pdf)

Пример для бинарной релевантности: вход — уникальная упорядоченная выдача и множество отложенных релевантных ID. Для пустой истории ниже явно принято значение 0; при усреднении можно выбрать другой протокол, но его нужно описать.

```python
def ranking_metrics(recommendations, relevant, k=5):
    if k <= 0:
        raise ValueError("k must be positive")
    if len(set(recommendations)) != len(recommendations):
        raise ValueError("Recommendations must contain unique IDs")
    relevant = set(relevant)
    hits = 0
    precision_sum = 0.0
    reciprocal_rank = 0.0
    for rank, item in enumerate(recommendations[:k], start=1):
        if item in relevant:
            hits += 1
            precision_sum += hits / rank
            if reciprocal_rank == 0.0:
                reciprocal_rank = 1.0 / rank
    return {
        "precision": hits / k,
        "recall": hits / len(relevant) if relevant else 0.0,
        "ap": precision_sum / min(k, len(relevant)) if relevant else 0.0,
        "rr": reciprocal_rank,
    }
```

Precision здесь делится на запрошенное K даже при короткой выдаче: недостающие позиции не считаются попаданиями. MAP и MRR получаются усреднением `ap` и `rr` по одному и тому же набору пользователей. В отличие от прежнего примера, число релевантных объектов нормируется, а RR учитывает только первое попадание.


# Reading list


##  Common resources

* [Recommender Systems](https://github.com/yandexdataschool/recsys_course/tree/2026_spring)
* [DeepRecSys](https://github.com/KhrylchenkoKirill/DeepRecSys/tree/main)
* [Personalized Machine Learning book.pdf](https://cseweb.ucsd.edu/~jmcauley/pml/pml_book.pdf)
* [Recommendations in Lyft](https://eng.lyft.com/the-recommendation-system-at-lyft-67bc9dcc1793)
* [Lyft Engineering: geo embeddings](https://eng.lyft.com/lyft2vec-embeddings-at-lyft-d4231a76d219)
* [recys design](https://www.theinsaneapp.com/2021/03/system-design-and-recommendation-algorithms.html)

## Recsys tricks

* [Position bias](https://eugeneyan.com/writing/position-bias/)
* [Bragin: position bias](https://www.youtube.com/watch?v=5dEzcKTkojQ&ab_channel=ODSAIRu)
* [Propensity score](https://towardsdatascience.com/a-review-of-propensity-score-modelling-approaches-19af9ecd60d9)
* [Propensity modeling](https://youtu.be/NdZaM0_mhVM?si=FKOgpcwvnmV_gg8Q)
* [Beyong propensity](https://www.notion.so/acabce8dc0de4bbdb6d61966432e3e5c?pvs=21)
* [Counterfactual-evaluation](https://eugeneyan.com/writing/counterfactual-evaluation/)
* [Propensity score matching](https://youtu.be/eCTqp227xvo?si=Yl5wgtsVbE3ueRi4)
* [counters-in-recommendations](https://roizner.medium.com/counters-in-recommendations-from-exponential-decay-to-position-debiasing-30a6175bba5)

## Cases

* [Beyond Ranking: Optimizing Whole-Page Presentation](https://dl.acm.org/doi/pdf/10.1145/2835776.2835824)
* [Pinterest blog overview](https://www.notion.so/Pinterest-Blog-overview-d5a47fdceb1d442f8196d1a20c892834?pvs=21)
* [Learning to rank introduction](https://medium.com/@yahya12/introduction-to-learning-to-rank-666d39a50a39)
* [Deep Learning Recommender Systems - Cristian Martinez, Ilia Ivanov](https://www.youtube.com/live/LWAQUgJOYm0?si=7Xqs4Nb12fCqkr5t)
* [Innovative recommendations applications using Two tower embeddings in Uber](https://www.uber.com/en-GB/blog/innovative-recommendation-applications-using-two-tower-embeddings/?uclick_id=982ceced-4874-4793-8a00-9bfa528d87cc)
* [Two tower](https://habr.com/ru/companies/wildberries/articles/938938/) from Wildberries
* [Two tower GPU training](https://medium.com/pinterest-engineering/gpu-serving-two-tower-models-for-lightweight-ads-engagement-prediction-5a0ffb442f3b)
* [Entropy Sampling — How to balance “relevance” and “surprise” in recommendation](https://medium.com/@reika.k.fujimura/entropy-sampling-how-to-balance-relevance-and-surprise-in-recommendation-2223417a38ce)
* [generating-item-recommendatations-with-open-source-service-metarank](https://medium.com/metarank/generating-item-recommendatations-with-open-source-personalization-service-metarank-49f0689d8e8d)
* [Metadata item2vec](https://medium.com/swiggy-bytes/item2vec-with-metadata-incorporating-side-information-in-item-embeddings-167fb8d3f404)
* [Twitter recommendations algorithm](https://www.linkedin.com/feed/update/activity:7047936669689233409) + [Linkedin post](https://www.linkedin.com/feed/update/activity:7047964173841879040)
* [SVD vs matrix factorisation](https://www.cse.iitd.ac.in/~mausam/papers/cikm21.pdf)
* [Neo4j graph recommender system](https://medium.com/@susmitpy/recommender-system-using-neo4j-hands-on-part-2-557c36772c7)
* [optimizing-connections-mathematical-optimization-within-graphs](https://towardsdatascience.com/optimizing-connections-mathematical-optimization-within-graphs-7364e082a984)
* [Instagramm recsys](https://engineering.fb.com/2023/08/09/ml-applications/scaling-instagram-explore-recommendations-system/?trk=feed_main-feed-card_feed-article-content)
* [Uber two tower](https://www.uber.com/en-GB/blog/innovative-recommendation-applications-using-two-tower-embeddings/?uclick_id=982ceced-4874-4793-8a00-9bfa528d87cc&utm_source=substack&utm_medium=email)
* [personalized-recommendations-two-tower-models-for-retrieval](https://medium.com/@ManishChablani/personalized-recommendations-two-tower-models-for-retrieval-c934c140089a)
* [Time-Aware Item Weighting for the Next Basket Recommendations](https://arxiv.org/pdf/2307.16297.pdf)
* [counters-in-recommendations-from-exponential-decay-to-position-debiasing](https://roizner.medium.com/counters-in-recommendations-from-exponential-decay-to-position-debiasing-30a6175bba5)
* [[Youtube] Neural nets recommender (Avito)](https://youtu.be/FLiJSh3G5qo?si=U5u-icaStTfFjmZ-)
* [Recommender Systems with Generative Retrieval](https://arxiv.org/pdf/2305.05065.pdf)
* [SPAR: Personalized Content-Based Recommendation via Long Engagement Attention](https://huggingface.co/papers/2402.10555)
* [Linkedin recommender](https://blog.gopenai.com/paper-review-lirank-industrial-large-scale-ranking-models-at-linkedin-60bc5d21a332)
* [Next Basket Prediction](https://www.youtube.com/watch?v=7dCf9s4ZAv8)
* [scaling facebook recommender systems](https://engineering.fb.com/2023/08/09/ml-applications/scaling-instagram-explore-recommendations-system/)
* [foundation-model-for-personalized-recommendation](https://netflixtechblog.medium.com/foundation-model-for-personalized-recommendation-1a0bd8e02d39)
* [A Machine-Learning Item Recommendation System for Video Games](https://arxiv.org/pdf/1806.04900.pdf)
* [Personalized Bundle Recommendation in Online Games](https://arxiv.org/pdf/2104.05307.pdf)
* [Sequential Recommendation in Online Games with Multiple Sequences, Tasks and User Levels](https://arxiv.org/pdf/2102.06950.pdf)
* [4-stage recommender system](https://www.linkedin.com/feed/update/activity:7235938187540332544)
* [re-ranking in WB](https://t.me/wildrecsys/45)
* [RAG in ecom](https://youtu.be/EqUjf5X6IPE?t=3014)
* [Ecom recsys foundational model TubiFM](https://www.linkedin.com/posts/alexsalle_paper-drop-tubifm-a-foundation-model-approach-share-7465867722334248961-MFZ-/)

## Бандиты и RL

Материалы раздела перенесены в [лекцию о многоруких бандитах](lecture_03_multi_armed_bandits.md#материалы-bandits--rl).

# Other algorithms

* [Recommendations at MakeMyTrip](https://tech.makemytrip.com/)
* [Библиотека рекомендаций внутри Яндекса](https://youtu.be/WQZ6a8ryVvU)
* [Practical Lessons from Predicting clicks Facebook](http://quinonero.net/Publications/predicting-clicks-facebook.pdf)
* [BPR for recsys](https://towardsdatascience.com/recommender-system-using-bayesian-personalized-ranking-d30e98bba0b9)
* [Multi-objective ranking](https://medium.com/@ebaytechblog/multi-objective-ranking-for-promoted-auction-items-293bf204574f)
* [multi-relevance-ranking-model-for-similar-item-recommendation](https://medium.com/@ebaytechblog/multi-relevance-ranking-model-for-similar-item-recommendation-a1c834938f0f)
* [introduction to ranking algorithms](https://medium.com/towards-data-science/introduction-to-ranking-algorithms-4e4639d65b8)
* [Hastie](https://hastie.su.domains/ISLP/ISLP_website.pdf)
* [FeedRec: News Feed Recommendation with Various User Feedbacks](https://arxiv.org/abs/2102.04903)

## Seacrh

* [Sparse information Retrieval](https://itnext.io/deep-learning-in-information-retrieval-part-i-introduction-and-sparse-retrieval-12de0423a0b9)
* [information retrieval](https://dl.acm.org/doi/book/10.1145/3674127)
* [how-to-build-a-generative-search-engine-for-your-local-files-using-llama-3](https://towardsdatascience.com/how-to-build-a-generative-search-engine-for-your-local-files-using-llama-3-399551786965)
* [Multi-modal RAG](https://www.deeplearning.ai/short-courses/building-multimodal-search-and-rag)
* [Semantic Search with Transformers and Faiss](https://towardsdatascience.com/how-to-build-a-semantic-search-engine-with-transformers-and-faiss-dcbea307a0e8)
* [TinySearch](https://arxiv.org/pdf/1908.02451.pdf)
* [hybrid search](https://www.innoventsolutions.com/search-technology/mongos-guide-to-effective-hybrid-search/)
* [reciprocal rank fusion](https://www.mongodb.com/docs/atlas/atlas-vector-search/tutorials/reciprocal-rank-fusion/)
* [zincsearch](https://zincsearch-docs.zinc.dev/api/search/search/#response)
* [dagster](https://medium.com/indiciumtech/data-ingestion-with-the-dagster-embedded-elt-library-60d860321d45)
* [zincsearch](https://zincsearch-docs.zinc.dev/)
* [lattice-retrieval](https://huggingface.co/erikkaum/lattice-retrieval)
* [Knowledge Distillation for Enhancing Walmart E-commerce Search Relevance Using Large Language Models](https://arxiv.org/abs/2505.07105)

## Deep Learning in Information Retrieval

* [Part 1: sparse retrieval](https://itnext.io/deep-learning-in-information-retrieval-part-i-introduction-and-sparse-retrieval-12de0423a0b9)
* [Part 2: dense retrieval](https://medium.com/@aikho/deep-learning-in-information-retrieval-part-ii-dense-retrieval-1f9fecb47de9)
* [Part 3: deep learning](https://itnext.io/deep-learning-in-information-retrieval-part-iii-ranking-da511f2dc325)

## Search meetup

* [Yandex.Toloka:Search](https://www.youtube.com/watch?v=GenUVbQj1Qc)
* [Yandex.Market:Coldstart](https://www.youtube.com/watch?v=hKjM_Jv5PIg)
* [Aliexpress:Search](https://www.youtube.com/watch?v=Z8RaotO4fZg)
* [Modern search systems](https://www.linkedin.com/posts/philipp-schmid-a6a2bb196_how-would-you-build-a-modern-search-engine-activity-7362746388637491201-CVVG): embeddings + transformers
* [ozon: query prediction](https://habr.com/en/companies/ozontech/articles/990180/)
* [AutoRu: ML&Search](https://youtu.be/5wv26h2ridM)
* [Search suggestions Citymobil](https://habr.com/ru/company/citymobil/blog/519556/)
* [VK: search](https://youtu.be/oMQjl8NBFuE)
* [UZUM: search](https://habr.com/ru/companies/uzum/articles/753094/)
* [UZUM: hybrid search](https://habr.com/ru/companies/uzum/articles/816773)
* [Hybrid search: eleasticsearch](https://www.elastic.co/what-is/hybrid-search)
* [instacart nulti modal search](https://tech.instacart.com/multi-modal-catalog-attribute-extraction-platform-at-instacart-5ebeb0073dfa)
* [RabotaRU: BERT in production](https://youtu.be/O589t08FfIY)
* [BERTtopic](https://towardsdatascience.com/topics-per-class-using-bertopic-252314f2640)
* [Build a Search Engine for Medium Stories Using Streamlit and Elasticsearch](https://betterprogramming.pub/build-a-search-engine-for-medium-stories-using-streamlit-and-elasticsearch-b6e717819448)
* [Персонализация поиска в Auto ru](https://www.youtube.com/watch?v=5wv26h2ridM)
* [Дедупликация объявлений в Циан](https://www.linkedin.com/posts/vladimir-dimitrov-4460b8242_%D0%B4%D0%B5%D0%B4%D1%83%D0%BF%D0%BB%D0%B8%D0%BA%D0%B0%D1%86%D0%B8%D1%8F-%D0%BE%D0%B1%D1%8A%D1%8F%D0%B2%D0%BB%D0%B5%D0%BD%D0%B8%D0%B8-ugcPost-7325052758502293504-iEWG/)
* [Строим поисковый движок](https://youtu.be/oMQjl8NBFuE) (Дмитрий Емец из VK очень подробно и по шагам)
* [Elasticsearch at SberMegaMarket](https://habr.com/ru/companies/sbermegamarket/articles/688216/)
* [Build search engine python](https://www.deepset.ai/blog/how-to-build-a-semantic-search-engine-in-python)
* [Semantic-search-with-s-bert-is-all-you-need](https://medium.com/mlearning-ai/semantic-search-with-s-bert-is-all-you-need-951bc710e160)
* [Bert Topic](https://medium.com/towards-data-science/bertopic-what-is-so-special-about-v0-16-64d5eb3783d9)
* [building-a-qa-semantic-search-engine-in-3-minutes](https://github.com/hanxiao/bert-as-service/blob/master/README.md#building-a-qa-semantic-search-engine-in-3-minutes) + [building-a-semantic-search-engine-using-open-source-components](https://blog.onebar.io/building-a-semantic-search-engine-using-open-source-components-e15af5ed7885)
* [ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over](https://arxiv.org/abs/2004.12832)
* [SBert for semantic search](https://www.linkedin.com/posts/maxbuckley_from-65-hours-to-5-seconds-how-sbert-empowered-activity-7390810937206788096-3nS4)
* [Bert: two encoder approach](https://www.linkedin.com/posts/maxbuckley_one-encoder-or-two-sentence-bert-sbert-activity-7394835704855293953-BBVP)
* [BERT fine-tuning](https://www.cloudskillsboost.google/course_sessions/3623482/video/377867)
* [Argus: autoregressive encoder-decoder (Yandex)](https://youtu.be/4dKc-KLaoyg?si=rLAJ2OHobKhKXYiE)
* [QDRANT: multimodal search](https://qdrant.tech/documentation/tutorials-build-essentials/multimodal-search/)

GPT

* [ChatGPT as recommender](https://arxiv.org/pdf/2304.10149.pdf)
* [Exploring ChatGPT’s Ability to Rank](https://arxiv.org/pdf/2303.07610.pdf)
* [Open search: hybrid model (tags + embeddings)](https://towardsdatascience.com/text-search-vs-vector-search-better-together-3bd48eb6132a)
* [hybrid search](https://medium.com/towards-data-science/how-to-use-hybrid-search-for-better-llm-rag-retrieval-032f66810ebe)
* [Hybrid Search: SPLADE (Sparse Encoder)](https://medium.com/@sowmiyajaganathan/hybrid-search-splade-sparse-encoder-neural-retrieval-models-d092e5f46913)
* [learn-to-rank-with-opensearch-and-metarank](https://medium.com/metarank/learn-to-rank-with-opensearch-and-metarank-3557fa70f8e8)
* [docs.metarank.ai/introduction/quickstart](https://docs.metarank.ai/introduction/quickstart)
* [efficient-semantic-search-over-unstructured-text-in-neo4j](http://efficient-semantic-search-over-unstructured-text-in-neo4j/)
*    [Weaviate + Distilbert search](https://towardsdatascience.com/a-sub-50ms-neural-search-with-distilbert-and-weaviate-4857ae390154)
* [search-rank-and-recommendations](https://medium.com/mlearning-ai/search-rank-and-recommendations-35cc717772cb)
* [neural embeddings in search](https://medium.com/@masoumzadeh/using-neural-embedding-approaches-in-e-commerce-search-engines-df1c119972ca)
* [Fast search engine](https://github.com/unum-cloud/usearch)
* [single-vector-embeddings-are-so-2022-theres-activity-7309963894104469504-fMmO](https://www.linkedin.com/posts/dannyjameswilliams_single-vector-embeddings-are-so-2022-theres-activity-7309963894104469504-fMmO)
* [netflixs-federated-graph](https://netflixtechblog.com/reverse-searching-netflixs-federated-graph-222ac5d23576)
* [pinterest search relevance](https://medium.com/pinterest-engineering/improving-pinterest-search-relevance-using-large-language-models-4cd938d4e892)
* [fine-tuning-text-embeddings](https://shawhin.medium.com/fine-tuning-text-embeddings-f913b882b11c)
* [emerging travel search](https://blog.emergingtravel.com/data-science-in-travel-tech-search-and-booking/)
* [Redis HNSW](https://www.linkedin.com/pulse/how-hierarchical-navigable-small-world-hnsw-algorithms-can-improve-8k7xc)
* [VectorDB](https://sarthakai.substack.com/p/a-vectordb-doesnt-actually-work-the)
* [Gemini embedding model](https://www.linkedin.com/posts/philipp-schmid-a6a2bb196_how-to-use-the-new-gemini-embedding-model-activity-7354039939996524545-LJck)
