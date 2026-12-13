# AI Product engineer

Датасеты хранятся в `course_datasets/`, модели, кэши и результаты — в `data/`. [Настройка путей и запуск](src/DATA_LAYOUT.md).

Всем привет! Вы в репозитории курса AI product engineer.

Who am I? Мой [linkedin](https://www.linkedin.com/in/aleksandr-dzhumurat/) и [tg: Машинист продакшна](https://t.me/locomotive_production_driver), где я пишу о продуктовом ML


Курс построен таким образом чтобы дать максимально широкое понимание темы “Запуск ML продукта” с глубоким пониманием каждого отдельного этапа

- Business understanding
- Exploratory data analysis
- Experiment planning
- MVP and prepare service for deploy


Курс включает

* базовый ML - разбираем основые основные алгоримы (c формулами!) и ML библитеки (от scikit-learn до sentence-transformers)
* воркшопы по ML тулам: MLFlow, Streamlit, Langfuse, hyperopt.
* сервисы и их взаимодействие: Docker, S3 (minIO), FastAPI, PineCone, Telegram как пользовательский интерфейc, Ollama


Чего не будет в курсе

- глубокого погпужения в нейросети не будет
- devops часть трогать не будем


Ресурсы
* Курс полностью доступен в Google Colab (ноутбуки адаптированы для запуска локально)
* Ссылка на данные для курса - скопируйие директорию с данными к себе [google drive](https://drive.google.com/drive/folders/1FMLKfNZZyFgzOhWjOiyeN3XvCsjT5-ET)
* [Вопросы к экзамену](slides/ml_breadth_questions.md) - тут по факту список вопросов для собесов
* [Введение в ML от Константина Воронцова](http://www.machinelearning.ru/wiki/images/f/fc/Voron-ML-Intro-slides.pdf)


## Содержание курса

| Неделя и тема | Ссылка |
| --- | --- |
| Неделя 1: Введение в ML. Линейная регрессия | [Материалы](#неделя-1-введение-в-ml-линейная-регрессия) |
| Неделя 2: Классификация | [Материалы](#неделя-2-классификация) |
| Неделя 3: Обучение без учителя (unsupervised) | [Материалы](#неделя-3-обучение-без-учителя-unsupervised) |
| Неделя 4: Деревья, градиентный бустинг, градиентный спуск | [Материалы](#неделя-4-деревья-градиентный-бустинг-градиентный-спуск) |
| Неделя 5: Feature engineering и CRISP-DM | [Материалы](#неделя-5-feature-engineering-и-crisp-dm) |
| Неделя 6: NLP | [Материалы](#неделя-6-nlp) |
| Неделя 6 (часть 2): Нейросети и основы LLM | [Материалы](#неделя-6-часть-2-нейросети-и-основы-llm) |
| Неделя 7: Нюансы обучения LLM. RAG | [Материалы](#неделя-7-нюансы-обучения-llm-rag) |
| Неделя 8: AI агенты | [Материалы](#неделя-8-ai-агенты) |
| Неделя 9: MLOps | [Материалы](#неделя-9-mlops) |
| Неделя 10: Поиск. Telegram бот | [Материалы](#неделя-10-поиск-telegram-бот) |
| Неделя 11: Рекомендательные системы | [Материалы](#неделя-11-рекомендательные-системы) |
| Неделя 12: Многорукие бандиты | [Материалы](#неделя-12-многорукие-бандиты) |
| Неделя 13: Дополнительные материалы | [Материалы](#неделя-13-дополнительные-материалы) |

# Структура курса

## Неделя 1: Введение в ML. Линейная регрессия

Перед первой лекцией подготовьте окружение: цель — убедиться, что удаётся подключиться к Google Colab.

| Материалы | Видео |
| --- | --- |
| **Подготовка окружения:**<br>• [Подготовка данных. Учимся работать в Google Colab](https://github.com/aleksandr-dzhumurat/ai_product_engineer/blob/main/slides/lecture_00_prepare_env.md#data-preparation) | [![Лекция 04 vol 1: Организация кода в ML проектах](http://img.youtube.com/vi/yFGYz8XAw30/0.jpg)](http://www.youtube.com/watch?v=yFGYz8XAw30 "Лекция 04 vol 1: Организация кода в ML проектах") |
| **Линейная регрессия:**<br>• [Cracking linear regression](https://github.com/aleksandr-dzhumurat/ai_product_engineer/blob/main/slides/lecture_02_vol_01_linear_regression.md)<br>• [Notebook: linear regression](https://github.com/aleksandr-dzhumurat/ai_product_engineer/blob/main/jupyter_notebooks/vol_00_pre_requirements_01_machine_learning_intro.ipynb) (задания для самостоятельного выполнения есть в записи) | [![Лекция 01 vol 1: введение в ML. Изучаем линейную регрессию](http://img.youtube.com/vi/sCIegfIcl10/0.jpg)](http://www.youtube.com/watch?v=sCIegfIcl10 "Лекция 01 vol 1: введение в ML. Изучаем линейную регрессию") |
| **Оверфиттинг (углублённое изучение):**<br>• [Notebook: Validation, generalization, overfitting](https://github.com/aleksandr-dzhumurat/ai_product_engineer/blob/main/jupyter_notebooks/vol_00_pre_requirements_05_machine_learning_validation_generalization_overfitting.ipynb) |  |

#### Домашка

- [Notebook: machine_learning_intro_hw_1.ipynb](https://github.com/aleksandr-dzhumurat/ai_product_engineer/blob/main/jupyter_notebooks/vol_00_pre_requirements_01_machine_learning_intro_hw_1.ipynb)

## Неделя 2: Классификация

| Материалы | Видео |
| --- | --- |
| **Классификация: основные метрики и алгоритмы:**<br>• [Cracking classification](https://github.com/aleksandr-dzhumurat/ai_product_engineer/blob/main/slides/lecture_02_vol_02_classification.md) — теория с углублённым разбором метрик<br>• [Notebook: classification](https://github.com/aleksandr-dzhumurat/ai_product_engineer/blob/main/jupyter_notebooks/vol_00_pre_requirements_02_machine_learning_classification.ipynb) |  |

#### Домашка

- [Notebook: machine_learning_intro_hw_2.ipynb](https://github.com/aleksandr-dzhumurat/ai_product_engineer/blob/main/jupyter_notebooks/vol_00_pre_requirements_01_machine_learning_intro_hw_2.ipynb)

## Неделя 3: Обучение без учителя (unsupervised)

Занятие на самостоятельное изучение.

| Материалы | Видео |
| --- | --- |
| **Кластеризация:**<br>• [Notebook: unsupervised algorithms](https://github.com/aleksandr-dzhumurat/ai_product_engineer/blob/main/jupyter_notebooks/vol_00_pre_requirements_05_unsupervised_intro.ipynb) — начните с введения в кластеризацию<br>• [Notebook: clustering algorithms implementation](https://github.com/aleksandr-dzhumurat/ai_product_engineer/blob/main/jupyter_notebooks/vol_04_deep_dive_10_unsupervised_learning_implementation.ipynb) — реализация алгоритма на Python |  |

#### Домашка

- [Notebook: unsupervised_hw.ipynb](https://github.com/aleksandr-dzhumurat/ai_product_engineer/blob/main/jupyter_notebooks/vol_00_pre_requirements_05_unsupervised_hw.ipynb)

## Неделя 4: Деревья, градиентный бустинг, градиентный спуск

| Материалы | Видео |
| --- | --- |
| **Деревья принятия решений и градиентный бустинг:**<br>• [Notebook: Trees, gradient boosting](https://github.com/aleksandr-dzhumurat/ai_product_engineer/blob/main/jupyter_notebooks/vol_04_deep_dive_09_trees_boosting.ipynb) |  |
| **Закрепление пройденного — градиентный спуск при обучении линейной регрессии:**<br>• [Notebook: linear regression SGD deep dive](https://github.com/aleksandr-dzhumurat/ai_product_engineer/blob/main/jupyter_notebooks/vol_00_pre_requirements_04_machine_learning_linear_regression_sgd_deep_dive.ipynb) |  |

## Неделя 5: Feature engineering и CRISP-DM

| Материалы | Видео |
| --- | --- |
| Базовая лекция про этапы ML проекта — пригодится при разработке курсового проекта.<br>• [Notebook: feature engineering](https://github.com/aleksandr-dzhumurat/ai_product_engineer/blob/main/jupyter_notebooks/vol_00_pre_requirements_06_feature_engineering.ipynb) | [![Лекция 01 vol 2: CRISP-DM](http://img.youtube.com/vi/7_ua8tWjQtA/0.jpg)](http://www.youtube.com/watch?v=7_ua8tWjQtA "Лекция 01 vol 2: CRISP-DM") |
| Стадии CRISP-DM: создаём систему модерации контента<br>• [Notebook: ML_project_flow.ipynb](https://github.com/aleksandr-dzhumurat/ai_product_engineer/blob/main/jupyter_notebooks/vol_01_ml_products_01_ML_project_flow.ipynb) | [![Лекция 04 vol 2: Стадии CRISP-DM, создаем систему модерации контента](http://img.youtube.com/vi/NZrgApPYkpk/0.jpg)](http://www.youtube.com/watch?v=NZrgApPYkpk "Лекция 04 vol 2: Стадии CRISP-DM, создаем систему модерации контента") |

## Неделя 6: NLP

Обработка текстов.

| Материалы | Видео |
| --- | --- |
| • [Notebook: nlp_problems.ipynb](https://github.com/aleksandr-dzhumurat/ai_product_engineer/blob/main/jupyter_notebooks/vol_01_ml_products_03_nlp_problems.ipynb)<br>• [Notebook: предобученные эмбеддинги, классификация текста на PyTorch](https://github.com/aleksandr-dzhumurat/ai_product_engineer/blob/main/jupyter_notebooks/vol_04_deep_dive_13_pretrained_vectors.ipynb) | [![Лекция 03 vol 1 Векторизация текста Bag of Words](http://img.youtube.com/vi/h0XiVQ-OvOI/0.jpg)](http://www.youtube.com/watch?v=h0XiVQ-OvOI "Лекция 03 vol 1 Векторизация текста Bag of Words") |

#### Домашка

- [Notebook: nlp_problems_hw.ipynb](https://github.com/aleksandr-dzhumurat/ai_product_engineer/blob/main/jupyter_notebooks/vol_01_ml_products_03_nlp_problems_hw.ipynb)

## Неделя 6 (часть 2): Нейросети и основы LLM

| Материалы | Видео |
| --- | --- |
| • [Notebook: neural networks](https://github.com/aleksandr-dzhumurat/ai_product_engineer/blob/main/jupyter_notebooks/vol_04_deep_dive_11_neural_networks.ipynb) — введение в нейросети<br>• [Cracking LLM basics](https://github.com/aleksandr-dzhumurat/ai_product_engineer/blob/main/slides/cracking_llm/cracking_llm_basics.md) — обучение LLM |  |

## Неделя 7: Нюансы обучения LLM. RAG

| Материалы | Видео |
| --- | --- |
| • Теория: продолжаем обзор нюансов обучения LLM — [Cracking LLM basics](https://github.com/aleksandr-dzhumurat/ai_product_engineer/blob/main/slides/cracking_llm/cracking_llm_basics.md)<br>• Воркшоп: архитектурный подход RAG — [src/rag](https://github.com/aleksandr-dzhumurat/ai_product_engineer/blob/main/src/rag/README.md)<br>• [Notebook: ollama embeddings](https://github.com/aleksandr-dzhumurat/ai_product_engineer/blob/main/jupyter_notebooks/vol_02_ml_products_03_knowledgebase_rag.ipynb)<br>• [Notebook: RAG](https://github.com/aleksandr-dzhumurat/ai_product_engineer/blob/main/jupyter_notebooks/vol_02_ml_products_02_search_rag.ipynb) | [![Лекция 03 vol 2. Векторизация текста Word2Vec Transformers](http://img.youtube.com/vi/csqW3HF_3p8/0.jpg)](http://www.youtube.com/watch?v=csqW3HF_3p8 "Лекция 03 vol 2. Векторизация текста Word2Vec Transformers") |

## Неделя 8: AI агенты

| Материалы | Видео |
| --- | --- |
| • [План лекции: AI agents](https://github.com/aleksandr-dzhumurat/ai_product_engineer/blob/main/slides/lecture_08_vol_02_ai_agents.md)<br>• Практическая часть: [Google ADK framework](https://github.com/aleksandr-dzhumurat/ai_product_engineer/tree/main/dockerfiles/agent)<br>• [Building AI travel agent using Google ADK and Langfuse](https://medium.com/@alexandrdzhumurat/building-a-production-ready-ai-travel-agent-using-google-adk-and-langfuse-fc08f8ac1b3c) | [![Лекция 07: AI агенты](http://img.youtube.com/vi/5RabCJMPJE8/0.jpg)](http://www.youtube.com/watch?v=5RabCJMPJE8 "Лекция 07: AI агенты") |

**Проекты для самостоятельного ревью:**

- [google_adk_travel_assistant](https://github.com/aleksandr-dzhumurat/google_adk_travel_assistant)
- [tg_ai_bot_template](https://github.com/aleksandr-dzhumurat/tg_ai_bot_template)
- [Building AI travel agent using Google ADK and Langfuse](https://medium.com/@alexandrdzhumurat/building-a-production-ready-ai-travel-agent-using-google-adk-and-langfuse-fc08f8ac1b3c)

## Неделя 9: MLOps

Как проводить демки — создание http сервисов и другие хитрости.

| Материалы | Видео |
| --- | --- |
| [MLOps: введение](https://github.com/aleksandr-dzhumurat/ai_product_engineer/blob/main/slides/lecture_09_mlops_intro.md) |  |
| **Вывод модели в продакшн: чеклист**<br>• [Notebook: machine_learning_production_docker.ipynb](https://github.com/aleksandr-dzhumurat/ai_product_engineer/blob/main/jupyter_notebooks/vol_01_ml_products_02_machine_learning_production_docker.ipynb)<br>Рассказ про system design, логирование, мониторинг. | [![Лекция 02 vol 1: Вывод модели в продакшн: чеклист](http://img.youtube.com/vi/xXCzeXK3y80/0.jpg)](http://www.youtube.com/watch?v=xXCzeXK3y80 "Лекция 02 vol 1: Вывод модели в продакшн: чеклист") |
| **Упаковка Docker. Streamlit**<br>• Разбираем как работает [train.py](https://github.com/aleksandr-dzhumurat/ai_product_engineer/blob/main/src/train.py) (до объяснения inference) | [![Лекция 02 vol 2: Вывод модели в продакшн: упаковка Docker. Streamlit](http://img.youtube.com/vi/przsL26slSA/0.jpg)](http://www.youtube.com/watch?v=przsL26slSA "Лекция 02 vol 2: Вывод модели в продакшн: упаковка Docker. Streamlit") |
| **Трекинг экспериментов. MLflow + Hyperopt in action**<br>• Разбираем код логирования экспериментов [parameters_tuning.py](https://github.com/aleksandr-dzhumurat/ai_product_engineer/blob/main/src/parameters_tuning.py)<br>• [Notebook: mflow_powered_classifier.ipynb](https://github.com/aleksandr-dzhumurat/ai_product_engineer/blob/main/jupyter_notebooks/vol_01_ml_products_02_mflow_powered_classifier.ipynb) | [![Лекция 05: Трекинг экспериментов. MLFlow.](http://img.youtube.com/vi/Zeo6fqrTc1A/0.jpg)](http://www.youtube.com/watch?v=Zeo6fqrTc1A "Лекция 05: Трекинг экспериментов. MLFlow.") |

#### Домашка

- [Notebook: machine_learning_production_docker_hw.ipynb](https://github.com/aleksandr-dzhumurat/ai_product_engineer/blob/main/jupyter_notebooks/vol_01_ml_products_02_machine_learning_production_docker_hw.ipynb)

## Неделя 10: Поиск. Telegram бот

Интеграция поискового сервиса с Telegram-ботом (+ CLI).

| Материалы | Видео |
| --- | --- |
| **Поиск. ElasticSearch**<br>• [Notebook: ml_products_01_search.ipynb](https://github.com/aleksandr-dzhumurat/ai_product_engineer/blob/main/jupyter_notebooks/vol_02_ml_products_01_search.ipynb) | [![Лекция 06 vol 01: Поиск. ElasticSearch](http://img.youtube.com/vi/aD6q_KAq6LU/0.jpg)](http://www.youtube.com/watch?v=aD6q_KAq6LU "Лекция 06 vol 01: Поиск. ElasticSearch") |
| **Telegram бот**<br>• [Лекция: Telegram бот](https://github.com/aleksandr-dzhumurat/ai_product_engineer/blob/main/slides/lecture_10_vol_02_telegram_bot.md) | [![Лекция 09: Telegram бот + AI agent](http://img.youtube.com/vi/CJAptUEGojA/0.jpg)](http://www.youtube.com/watch?v=CJAptUEGojA "Лекция 09: Telegram бот + AI agent") |

## Неделя 11: Рекомендательные системы

| Материалы | Видео |
| --- | --- |
| • [Recsys, Search, Ranking reading list](https://github.com/aleksandr-dzhumurat/ai_product_engineer/blob/main/slides/lecture_05_recommender_system.md)<br>• Код обучения и демо: [Notebook: recommendation_system.ipynb](https://github.com/aleksandr-dzhumurat/ai_product_engineer/blob/main/jupyter_notebooks/vol_03_sys_design_01_recommendation_system.ipynb) | [![Лекция 08 vol 01: Введение в рекомендательные системы: content-based](http://img.youtube.com/vi/QQaCfwuR8gE/0.jpg)](http://www.youtube.com/watch?v=QQaCfwuR8gE "Лекция 08 vol 01: Введение в рекомендательные системы: content-based") |
| **Коллаборативная фильтрация:**<br>• [Notebook: recommendation_system_collaborative.ipynb](https://github.com/aleksandr-dzhumurat/ai_product_engineer/blob/main/jupyter_notebooks/vol_03_sys_design_02_recommendation_system_collaborative.ipynb) |  |
| **Двухуровневые рексис:**<br>• [Notebook: recommendation_system_ecom.ipynb](https://github.com/aleksandr-dzhumurat/ai_product_engineer/blob/main/jupyter_notebooks/vol_03_sys_design_03_recommendation_system_ecom.ipynb) |  |

#### Домашка

- [Notebook: recommendation_system_hw.ipynb](https://github.com/aleksandr-dzhumurat/ai_product_engineer/blob/main/jupyter_notebooks/vol_03_sys_design_01_recommendation_system_hw.ipynb)

## Неделя 12: Многорукие бандиты

Многорукие бандиты как пример realtime ML, изучаем FastAPI.

| Материалы | Видео |
| --- | --- |
| [Multi-armed bandits](https://github.com/aleksandr-dzhumurat/ai_product_engineer/blob/main/slides/lecture_03_multi_armed_bandits.md) | [![Многорукие бандиты](http://img.youtube.com/vi/3jurSlIe2Q8/0.jpg)](https://youtu.be/3jurSlIe2Q8?si=BKfPlgMis6G77ZTg "Многорукие бандиты") |

## Неделя 13: Дополнительные материалы

Если нужно освежить базовые знания:

- [Notebook: Основы вероятности](https://github.com/aleksandr-dzhumurat/ai_product_engineer/blob/main/jupyter_notebooks/vol_04_deep_dive_00_probability.ipynb)
  * [применение для system design](https://github.com/aleksandr-dzhumurat/ai_product_engineer/blob/main/slides/probability_statistics_ab_tests.md)
- [Notebook: Задачи на теорию вероятностей (домашка)](https://github.com/aleksandr-dzhumurat/ai_product_engineer/blob/main/jupyter_notebooks/vol_04_deep_dive_00_probability_hw_1_proba.ipynb)
- [Notebook: Naive Bayes classifier](https://github.com/aleksandr-dzhumurat/ai_product_engineer/blob/main/jupyter_notebooks/vol_04_deep_dive_00_probability_hw_2_naive_bayes.ipynb)
- [Notebook: Аналитика (домашка)](https://github.com/aleksandr-dzhumurat/ai_product_engineer/blob/main/jupyter_notebooks/vol_04_deep_dive_00_probability_hw_3_stat.ipynb)
- [Notebook: Вычисление конверсии (домашка)](https://github.com/aleksandr-dzhumurat/ai_product_engineer/blob/main/jupyter_notebooks/vol_04_deep_dive_07_analytics_conversions_hw.ipynb)

Для углублённого изучения:

- [Notebook: анализ больших данных в Polars](https://github.com/aleksandr-dzhumurat/ai_product_engineer/blob/main/jupyter_notebooks/vol_04_deep_dive_08_spark_big_data_analysis.ipynb)
- [Notebook: эмбеддинги изображений](https://github.com/aleksandr-dzhumurat/ai_product_engineer/blob/main/jupyter_notebooks/vol_04_deep_dive_12_image_embeddings.ipynb)

# Курсовой проект

Для курсового проекта нужно выбрать и реализовать в составе команды ML проект. Идеал - команда из трех специалистов

- Аналитик
- Data Scientist
- ML engineer

В качестве источника данных выбираем [Delivery Hero Recommendation Dataset](https://dl.acm.org/doi/pdf/10.1145/3604915.3610242)

**Важно:** данныe [доступны в Google Drive](https://github.com/deliveryhero/dh-reco-dataset)

Темы курсовых проектов представлены ниже (нужно выбрать одну тему на команду)

Курсовой проект должен состоять из трех частей

- EDA (jupyter notebook) - делает Data аналитик
- Модель - делает Data Scientist на основании
- Интерфейс (Streamlit, либо React) - делает ML инженер

## Рекомендательная система

- [Прогноз корзины](https://youtu.be/872uZTqY85k?si=pGfQaKTrsM9XflZE)
- Рекомендация нового ресторана для пользователя
- [Товары-заменители](https://youtu.be/tbTekebpK6E?si=iYBMOsgBryCcsZUd)
- Блок “С этим товаром покупают”
- [Алгоритм DPP](https://github.com/laming-chen/fast-map-dpp/blob/master/dpp.py): добавить в рекомендательный сервис механизмы разнообразия

## Контентные сервисы

- [Категоризация товаров](https://www.youtube.com/watch?v=38P2RIkHolQ&t=1240s): прогноз кухни для продукта
- Составление рациона на день на основе предпочтений пользователя
- Автокомплит поисковой строки
- кросс-рекомендации ресторанов между городами

## Оптимизация маркетплейса

- Модель ценности заказа для курьера (какой заказ выбрать по расстоянию и цене)
- [Прогнозирование спроса в районе](https://youtu.be/YnsJ4l0Z3o8?si=_jp3JkGEgZjUrvUS)
- [Cимуляция города](https://youtu.be/F_bN3CuRPU8?si=TKbazVflyi7ED_R4)
- Поиск локации локации для ресторана
