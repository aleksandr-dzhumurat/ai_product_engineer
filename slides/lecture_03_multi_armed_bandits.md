# Multi-armed bandits

## Ноутбуки и порядок практики

| Шаг | Ноутбук | Что сделать |
| --- | --- | --- |
| 1 | [WikiArt: сбор данных и запуск ArtSwipe](../src/scraping/scraping_docs/wikiart.md) | Подготовьте данные WikiArt, запустите приложение командой `make artworks-ui` и проверьте, как лайки влияют на выбор следующих художников. Разберите исследование и использование предпочтений в `sample_content`. |

[slides](https://docs.google.com/presentation/d/1GS2_QXwMtLdmgfZPF4rzYWYUjdEh_gRZK9hwyCMpHKg/edit?usp=sharing)

[MVP](https://github.com/aleksandr-dzhumurat/multi_armed_bandit_service)

![multi_armed_bandit](img/multi_armed_bandit.png)

Вопросы для самопроверки
* Основные алгоритмы многоруких бандитов: eps-greedy, UCB1.
* контекстуальные многорукие бандиты. Байесовские бандиты.


## От рекомендаций к бандитам `[58:28 – 1:05:31]`

Этот раздел продолжает [лекцию о рекомендательных системах](lecture_05_recommender_system.md). Таймкоды относятся к её записи: **58:28** — холодный старт и быстро меняющийся каталог, **1:01:10** — сбор обратной связи в реальном времени.

Коллаборативной модели нужна история взаимодействий. Когда появляются новые акции, видео или художники, система должна не только использовать накопленный опыт, но и выбирать показы, которые принесут новую информацию. В этом состоит задача **exploration / exploitation**.

Рука — доступное действие, например выбор объекта или категории для показа. Награда — заранее определённая реакция: клик, содержательный просмотр или лайк. Система выбирает действие, наблюдает реакцию и обновляет оценку. Простой неконтекстный бандит делит статистику между пользователями; для персонального выбора нужно учитывать контекст или явно разделять статистику.

```mermaid
flowchart LR
    C["Доступные действия и контекст"] --> P["Политика выбора"]
    P --> A["Показ объекта"]
    A --> E["Событие реакции"]
    E --> R["Награда по заданному правилу"]
    R --> U["Обновить статистику выбранного действия"]
    U --> P
```

В простейшем случае хранят показы и число положительных исходов. Оценку доли положительных реакций рассчитывают по завершённым наблюдениям с определённым окном ожидания: ещё не пришедшую реакцию нельзя сразу считать отрицательной. Полезно записывать ID показа, действие, контекст, вероятность выбора и время, чтобы корректно связать ответ с показом и анализировать политику.

В записи предлагается прогрев и исключение объекта после пяти показов без лайков. Это иллюстрация риска, а не универсальное правило: даже при истинной вероятности лайка 20% шанс получить ноль лайков за пять независимых показов равен **0.8⁵ ≈ 32.8%**. Раннее окончательное исключение легко потеряет хороший объект. Нужно учитывать неопределённость и сохранять возможность исследования.

### Основные способы выбора

| Метод | Как балансирует опыт и исследование |
| --- | --- |
| ε-greedy | С вероятностью ε выбирает случайно, иначе — максимальную оценку ожидаемой награды |
| UCB | Добавляет к оценке награды бонус за неопределённость |
| Thompson sampling | Сэмплирует параметры из апостериорного распределения и выбирает лучшее действие при этом сэмпле |
| Контекстный бандит | Оценивает полезность действия с учётом признаков текущего запроса |

Бандит тоже использует историю — накопленные наблюдения о наградах. Его отличие от периодически обучаемого рекомендателя здесь в том, что политика управляет сбором новой обратной связи и может обновляться после событий. Наличие случайного выбора само по себе не делает эвристику полноценной обучаемой бандитной политикой.

## ArtSwipe: сэмплинг и обратная связь

Демо и команды запуска находятся в [разделе ArtSwipe](lecture_05_recommender_system.md#artworks-recsys). Ниже перенесён подробный разбор sampler, включая схему обработки лайка и следующего показа. Изображения интерфейса загружаются по ссылкам WikiArt; алгоритм работает с тегами художников, а не с пикселями картин.

### Следующая карточка: сэмплинг и многорукие бандиты

Маршрут [`POST /sample`](../src/recsys/content_api.py#L245) принимает `user_name`, получает историю через [`UserDB.get_user_actions`](../src/recsys/content_api.py#L180) и передаёт её в `sample_content`.

Если история есть, при `eps=0.3` sampler примерно в 30% вызовов выбирает случайный тег каталога — **исследование**. В остальных вызовах выбирает тег из событий с лайками — **использование известных предпочтений**. Если лайков нет, также выбирает случайный тег. По тегу ищет художников и случайно выбирает одного; если совпадений нет, берёт случайного художника из всего каталога.

Такой сэмплинг иллюстрирует **механизм многоруких бандитов (multi-armed bandits)**: система одновременно использует известные предпочтения и пробует новые варианты, чтобы получать обратную связь. В этой постановке:

| Понятие бандита | Соответствие в ArtSwipe |
| --- | --- |
| Рука / действие | Выбрать тег, затем художника для показа |
| Награда | Реакция пользователя; например, лайк можно считать наградой 1, дизлайк — 0 |
| Exploration, исследование | Попробовать случайный тег из каталога |
| Exploitation, использование опыта | Выбрать тег из истории лайков |
| Параметр ε | `eps` в [`sample_content`](../src/recsys/content_api.py#L108), задающий вероятность случайной ветки |

Пример: пользователь лайкал импрессионистов. Если показывать только их, система может никогда не узнать, что ему нравится и сюрреализм. Исследующая ветка оставляет шанс на новые направления, а использование истории помогает не превращать всю ленту в случайные показы. При наличии лайков `eps=0.3` означает примерно 30% исследующих выборов и 70% выборов из истории, но не гарантирует такую пропорцию в каждой короткой сессии.

**Граница аналогии с ε-greedy.** В классическом ε-greedy оценивают ожидаемую награду каждой руки и в использующей ветке выбирают руку с максимальной оценкой. Текущий код делает проще: случайно выбирает запись из лайкнутых тегов. Повторяющиеся теги получают больший шанс, но число лайков не нормируется на число показов. Поэтому это упрощённая эвристика по принципу многоруких бандитов, а не полноценная реализация классического ε-greedy или обученного контекстного бандита. Числовые награды 1/0 выше — учебная интерпретация: сейчас код сохраняет строки `like` и `dislike`, а не обновляет оценки наград.

Для следующего шага можно хранить по каждому тегу число показов и реакций, обновлять оценку награды после ответа пользователя и выбирать лучший тег в exploitation-ветке. При этом пропуск не следует автоматически считать дизлайком: правило получения награды нужно определить отдельно. Подробнее: [Sutton & Barto, глава 2 — многорукие бандиты](https://web.stanford.edu/class/psych209/Readings/SuttonBartoRL.pdf).

Sampler возвращает только `item_id` и `item_tag` для одной карточки, а не ранжированный top-K.

Важные ограничения текущего кода:

* `item_tag` — тег, по которому sampler выбрал показ. Лайк сохраняет именно этот тег, а не все направления понравившегося художника.
* Словарь тегов включает направления и области деятельности, но поиск совпадений выполняется только по `artist_movement`. Для тега области деятельности может сработать случайный fallback.
* Дизлайки и ранее оценённые художники не исключаются: возможны повторные показы.
* Пропуск через **Next artist →** не записывает событие показа или оценки.

### Что происходит после лайка или дизлайка

[`record_action`](../src/recsys/artworks_streamlit_app.py#L92) отправляет `user_token`, `user_name`, `item_id`, `item_tag` и `action_type` в [`POST /action`](../src/recsys/content_api.py#L230). [`UserDB.push_action`](../src/recsys/content_api.py#L194) сохраняет событие, после чего UI сбрасывает текущую карточку и запрашивает новый `/sample`.

```mermaid
flowchart TD
    A["Лайк или дизлайк в интерфейсе"] --> B["POST /action: сохранить событие"]
    B --> C["POST /sample: получить историю пользователя"]
    C --> D["Выбрать тег и следующего художника"]
    D --> E["GET /items/id: показать профиль и работы"]
    E --> F["GET /recommend/id: похожие на этого автора"]
    F --> G["Continue the discovery"]
```

Сохранение события не означает переобучение TF-IDF. Лайки влияют на выбор следующего тега, а блок похожих авторов продолжает использовать только вектор текущего художника. Пользователи и события хранятся в [`InMemoryStorage`](../src/recsys/content_api.py#L152): после перезапуска API эта история теряется.

В модуле также есть [`user_tags_ranking`](../src/recsys/content_api.py#L25), которая учитывает положительные и отрицательные теги, но текущие маршруты и sampler её не вызывают. Поэтому её поведение нельзя приписывать работающему интерфейсу.


## Самостоятельная работа

Добавьте журнал показов и явное правило награды. Замените выбор лайкнутого тега на ε-greedy с оценкой награды на действие, затем сравните с текущей эвристикой. Проверьте поведение при отсутствии истории, задержке реакции и перезапуске API. Не называйте текущий sampler полноценным ε-greedy до этих изменений.

## Материалы: Bandits & RL

* [RL in recsys, overview](https://scitator.medium.com/rl-in-recsys-an-overview-e02815019a8f)
* [Deep reinforcement learning from human preferences](https://arxiv.org/abs/1706.03741)
* [Yandex Taxi: transformers Next Best Action](https://www.youtube.com/watch?v=GdFqJPYyR3Q&t=393s)
* [Transformers for personal recs](https://youtu.be/uG8vrdcDeJU?si=qHpew9m_1QiOTuKj)
* [RL: next best action](https://youtu.be/gtmQ7A5_TPY?t=551)
* [Paper Review: RecMind: Large Language Model Powered Agent For Recommendation](https://andlukyane.com/blog/paper-review-recmind)
* [MakeMyTrip: contextual bandits](https://tech.makemytrip.com/deep-contextual-bandits-for-model-selection-774eec6e5603)
* [Contextual Bandits and Reinforcement Learning](https://towardsdatascience.com/contextual-bandits-and-reinforcement-learning-6bdfeaece72a)
* [https://www.realworldml.net/the-hands-on-reinforcement-learning-course](https://www.realworldml.net/the-hands-on-reinforcement-learning-course?trk=feed_main-feed-card_feed-article-content)
* [develop-your-first-ai-agent-deep-q-learning](https://medium.com/towards-data-science/develop-your-first-ai-agent-deep-q-learning-375876ee2472)
* [Lyft reinforcement learning platform](https://eng.lyft.com/lyfts-reinforcement-learning-platform-670f77ff46ec)
* [simulating-content-personalization-with-contextual-bandits](https://medium.com/mlearning-ai/simulating-content-personalization-with-contextual-bandits-6f4efb902af)
* [whats-next-using-multi-armed-bandits-in-a-content-feed](https://scott-in-2d.medium.com/whats-next-using-multi-armed-bandits-in-a-content-feed-285d76876d68)
* [Application of Multi-Armed Bandits to Promotion Ranking in MoMo](https://medium.com/@vvviet123/application-of-multi-armed-bandits-to-promotion-ranking-in-momo-eac28dbcf8bb)
* [News feed recommender with various feedback](https://arxiv.org/pdf/2102.04903.pdf)
* [MakeMyTrip: Sequential recommender (Bert4Rec)](https://tech.makemytrip.com/hotel-ranking-personalization-at-makemytrip-using-sequential-recommenders-bert4rec-fd02f994c1cd)
* [Generating diverse travel recommendations](https://medium.com/expedia-group-tech/generating-diverse-travel-recommendations-76688f49c812)
* [Evolution of search ranking at Thumbtack](https://medium.com/thumbtack-engineering/evolution-of-search-ranking-at-thumbtack-f7a69fd0da13)
* [accelerating-ranking-experimentation-at-thumbtack-with-interleaving](https://medium.com/thumbtack-engineering/accelerating-ranking-experimentation-at-thumbtack-with-interleaving-20cbe7837edf)
* [A better clickthrough-rate: how Pinterest upgraded everyones favorite engagement metric](https://medium.com/pinterest-engineering/a-better-clickthrough-rate-how-pinterest-upgraded-everyones-favorite-engagement-metric-27f6fa6cba14)
* [TikTok recommender](https://www.linkedin.com/posts/damienbenveniste_machinelearning-datascience-artificialintelligence-activity-7054840232403169281-JWN7?utm_source=share&utm_medium=member_desktop)
* [Personalized recommendations: Two tower models for retrieval](https://medium.com/@ManishChablani/personalized-recommendations-two-tower-models-for-retrieval-c934c140089a)
* [Yandex: neural net multi tower](https://www.youtube.com/watch?v=0ZU-FtLO4Fw&t=2157s)
* [tthe-rise-of-two-tower-models-in-recommender-systems](https://medium.com/towards-data-science/the-rise-of-two-tower-models-in-recommender-systems-be6217494831)
* [Personalising the Swiggy homepage layout part I](https://bytes.swiggy.com/personalising-the-swiggy-homepage-layout-part-i-1048dba5e703)
* [Uber ETA prediction](https://www.linkedin.com/posts/damienbenveniste_machinelearning-datascience-artificialintelligence-activity-7049763143027195904-U2jR?utm_source=share&utm_medium=member_desktop)
* [Uber Two Tower](https://www.uber.com/en-GB/blog/innovative-recommendation-applications-using-two-tower-embeddings/?uclick_id=982ceced-4874-4793-8a00-9bfa528d87cc)
* [TikTok retrieval](https://medium.com/@valeriybabushkin/article-review-of-deep-retrieval-learning-a-retrievable-structure-for-large-scale-recommendations-57a512e20397)
* [tech_makemytrip](https://tech.makemytrip.com/)
* [SaARec Amazon](https://github.com/microsoft/recommenders/blob/main/examples/00_quick_start/sasrec_amazon.ipynb)
* [Inside our recommender system: Data pipeline execution and monitoring](https://medium.com/tech-getyourguide/inside-our-recommender-system-data-pipeline-execution-and-monitoring-c95f1316cceb)
* [Factorization Machines](https://medium.com/@datadote/factorization-machines-pictures-code-pytorch-9fca1c300838)
* [Music recommendation in VK](https://habr.com/ru/companies/vk/articles/683152/)
* [Multi objective](https://medium.com/@subirverma/multi-objective-ranking-in-large-scale-e-commerce-recommender-systems-9bab88bc00a8)
* [Tabby transformers](https://open.substack.com/pub/alextuzovsky/p/which-architecture-to-choose-for)
* [Large Scale Retrieval for the LinkedIn Feed using Causal Language Models (https://arxiv.org/abs/2510.14223v1)](https://arxiv.org/abs/2510.14223v1)

* [Zen-meetup: multi-armed bandits](https://www.youtube.com/watch?v=VDhwkOi5Yvo)
