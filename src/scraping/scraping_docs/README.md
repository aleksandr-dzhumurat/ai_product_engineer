# Запуск scraping

Практическая инструкция для скриптов из `src/scraping`. Команды сверены с их CLI и текущим `Makefile`.

## Выбор сценария

| Задача | Скрипт / инструкция |
| --- | --- |
| Один раз собрать RSS/HTML выбранных блогов | [RSS/HTML](#rsshtml-один-запуск) |
| Сохранить JS-страницы и извлечь ссылки из MHTML | [Браузер и MHTML](#браузер-и-mhtml) |
| Постоянно собирать блоги и публиковать дайджест | [Планировщик](#планировщик-и-telegram-дайджест) |
| Скачать текст страниц из Markdown-списка ссылок | [Explore](#страницы-из-markdown-списка-explore) |
| Подготовить корпус документации Nebius / Tavily | [Корпус документации](#корпус-документации-nebius-и-tavily) |
| Собрать художников и произведения для ArtSwipe | [WikiArt](wikiart.md) |

RSS и браузерный сбор можно запускать без ключей Groq и Telegram. Они нужны для генерации и публикации дайджеста. WikiArt работает отдельно от блогового планировщика.

## 1. Окружение и рабочая директория

Выполните из корня репозитория:

```bash
cd src/scraping
uv venv
uv pip install --python .venv/bin/python -r requirements.txt
```

Это отдельное окружение `src/scraping/.venv`, которое использует локальный `Makefile`. Корневое `.venv` проекта и окружение scraping могут содержать разные зависимости.

**Далее все команды в этом файле выполняются из `src/scraping`.** В новом терминале сначала перейдите в эту директорию.

```bash
export DATA_DIR="$PWD/data"
mkdir -p "$DATA_DIR"
```

При таком запуске данные находятся в `src/scraping/data`, а не в корневом `data`. Для общего каталога проекта используйте вместо предыдущего `export`:

```bash
export DATA_DIR="$(cd ../.. && pwd)/data"
mkdir -p "$DATA_DIR"
```

`DATA_DIR` задавайте **до запуска Python**: некоторые модули вычисляют пути при импорте. Указанные явно `--output`, `--mhtml-dir` и `--input` имеют собственные пути; они не автоматически подставляются из `DATA_DIR`.

Скрипты запускаются по имени файла, например `.venv/bin/python blog_rss_scrapers.py`. Такой запуск позволяет им импортировать соседние `utils.py`, `metrics.py` и другие модули.

## 2. Настройки `.env`

Создайте файл **`src/scraping/.env`**. Это отдельный файл от `.env` в корне репозитория. Не заменяйте уже существующий файл: добавьте недостающие параметры.

Для команд `make` файл обязателен: `Makefile` содержит `include .env`. Если нужны только сборщики без внешних интеграций, достаточно существующего пустого `.env`.

Для дайджестов настройте:

```dotenv
GROQ_API_KEY=replace_with_your_key
GROQ_MODEL=openai/gpt-oss-20b
TG_BOT_TOKEN=replace_with_your_bot_token
CHANNEL_ID=@your_channel
```

| Переменная | Назначение |
| --- | --- |
| `DATA_DIR` | Каталог состояния и журналов; для прямых Python-команд экспортируйте в shell, как выше |
| `GROQ_API_KEY` | Ключ для генерации дайджеста через Groq API |
| `GROQ_MODEL` | Модель; показано текущее значение по умолчанию в `llm_client.py` |
| `GROQ_FALLBACK_MODEL` | Необязательная резервная модель |
| `GROQ_TPM_LIMIT` | Лимит токенов в минуту для модели/аккаунта; по умолчанию `8000` |
| `GROQ_BATCH_MAX_COMPLETION_TOKENS` | Лимит генерации на одну часть дайджеста; по умолчанию `3500` |
| `TG_BOT_TOKEN` | Токен бота, который публикует дайджест |
| `CHANNEL_ID` | Канал назначения: `@username` или числовой ID |
| `DISCORD_WEBHOOK_URL` | Необязательный адрес вебхука Discord (секрет): каждое сообщение бота дублируется туда со ссылкой на Telegram. Если здесь не задан, берётся из `.env` в корне репозитория; без него дублирование отключено |
| `GRAFANA_CLOUD_TOKEN` | Необязательный токен экспорта метрик (`metrics:write`); без него экспорт метрик отключён |
| `GRAFANA_LOGS_TOKEN` | Необязательный токен экспорта логов в Loki (`logs:write`); без него логи пишутся только локально |
| `GRAFANA_OTLP_ENDPOINT` | OTLP endpoint Grafana Cloud, без `/v1/metrics` на конце |
| `GRAFANA_OTLP_INSTANCE_ID` | ID инстанса Grafana Cloud для авторизации |
| `CLOAKBROWSER_LICENSE_KEY` | Лицензионный ключ CloakBrowser для браузерного захвата; см. [Лицензия CloakBrowser](#лицензия-cloakbrowser) |

`llm_client.py`, `tg_pusher.py` и `metrics.py` читают `.env` рядом со своими исходниками через `python-dotenv`. Уже экспортированные переменные имеют приоритет. При запуске через `make` переменные из `.env` экспортирует сам Makefile; для `DATA_DIR` удобно записать абсолютный путь.

Бот должен иметь право публиковать сообщения в канале. Для комментариев к дайджесту каналу нужна привязанная discussion group, доступная боту. Без найденной ветки обсуждения реализация публикует остальные разделы отдельными сообщениями в канале.

## RSS/HTML: один запуск

Посмотреть имена источников, не выполняя обход:

```bash
.venv/bin/python blog_rss_scrapers.py --list
```

Пробный сбор одного источника за последние 14 дней:

```bash
.venv/bin/python blog_rss_scrapers.py \
  --only "Netflix Tech Blog" \
  --days 14 \
  --output "$DATA_DIR/articles_test.jsonl"
```

Сбор всех источников за последние семь дней:

```bash
.venv/bin/python blog_rss_scrapers.py \
  --days 7 \
  --output "$DATA_DIR/articles.jsonl"
```

Имена для `--only` должны точно совпадать с `--list`. Можно передать несколько имён через пробел, каждое заключив в кавычки. Если ни одно имя не совпало, сборщик может сохранить пустой результат.

| Параметр | Поведение |
| --- | --- |
| `--sources PATH` | Другой реестр источников; по умолчанию `blog_sources.jsonl` рядом со скриптом |
| `--days N` | Оставить публикации за последние N дней; по умолчанию 14 |
| `--since YYYY-MM-DD` | Нижняя граница даты вместо `--days` |
| `--all-dates` | Отключить фильтрацию дат |
| `--only NAME ...` | Выбрать источники по точному имени |
| `--output PATH` | JSONL результата; по умолчанию `articles.jsonl` в рабочей директории |
| `--article-cache PATH` | Кэш дат статей для HTML fallback |
| `--journal PATH` | Журнал запусков |

Фильтр дат применяется после сбора: малое `--days` не гарантирует малое число HTTP-запросов. При наличии фида используется RSS/Atom, иначе сборщик ищет ссылки в HTML и извлекает даты статей.

**Результат CLI — отдельный JSONL, перезаписываемый при повторном запуске. Он не добавляет публикации в `events_log.jsonl`.** Этот файл создаёт блоговый оркестратор `feed.py`; MHTML-парсер также пишет события напрямую. Поэтому для полного дайджеста используйте цикл оркестратора ниже.

## Браузер и MHTML

### Захват страниц

```bash
.venv/bin/python browser_use.py \
  --scenario feed \
  --headless \
  --force \
  --output-dir "$DATA_DIR/mhtml"
```

CloakBrowser запускает Chromium, выполняет JavaScript и сохраняет `<stem>.mhtml` для каждой страницы из `browser_sites.jsonl`. При первом запуске может потребоваться загрузка браузерного бинарника. На Linux также нужны системные библиотеки Chromium; серверная цель `make setup` пытается их установить.

- `--headless` запускает без окна; для сервера этот флаг нужен.
- Без `--force` существующие MHTML пропускаются. С флагом выполняется попытка нового захвата.
- В режиме с окном дополнительно сохраняются PNG; headless-захват их не создаёт.
- `--sites PATH` задаёт другой реестр.
- Профиль браузера хранится в `src/scraping/profile`; не запускайте одновременно несколько процессов с этим профилем.

### Лицензия CloakBrowser

Новые версии `cloakbrowser` без ключа не запускают браузер. Вместо этого в лог пишется:

```text
CloakBrowser needs a license key.
Get one free (the latest build, 1 concurrent session):
https://cloakbrowser.dev/#claim=...
```

Бесплатный ключ подтверждается вручную по ссылке, автоматизировать этот шаг нельзя. Но это нужно сделать только один раз на каждую машину:

1. Откройте ссылку `#claim=...` из лога и подтвердите. Ключ появится на странице и придёт на почту. Ссылка персональная, не публикуйте её.
2. Сохраните ключ одним из способов. Библиотека ищет его в таком порядке: параметр `license_key=...`, затем переменная окружения, затем файл.
   - В `src/scraping/.env` (на сервере — в серверный `.env`):

     ```dotenv
     CLOAKBROWSER_LICENSE_KEY=replace_with_your_key
     ```

     `browser_use.py` импортирует `metrics.py`, а тот загружает `.env` до запуска браузера.
   - Или в файл, который не зависит от `.env` и порядка импортов:

     ```bash
     mkdir -p ~/.cloakbrowser
     echo 'replace_with_your_key' > ~/.cloakbrowser/license.key
     chmod 600 ~/.cloakbrowser/license.key
     ```

     Если задан `CLOAKBROWSER_CACHE_DIR`, файл должен лежать в `$CLOAKBROWSER_CACHE_DIR/license.key`.
3. Перезапустите процесс и проверьте лог (`make follow`): сообщения `needs a license key` больше не должно быть.

Бесплатный ключ даёт одну одновременную сессию. Это ещё одна причина не запускать параллельно несколько процессов `browser_use.py`.

Если ключ заводить не хочется, можно закрепить старую версию, которая работает с бесплатной сборкой без ключа (`cloakbrowser==0.5.10` в `requirements.txt`). Минус: сборка браузера перестанет обновляться.

### Парсинг сохранённых снимков

```bash
.venv/bin/python blog_feed_scrapers.py \
  --mhtml-dir "$DATA_DIR/mhtml" \
  --events "$DATA_DIR/events_log.jsonl" \
  --journal "$DATA_DIR/runs_journal.jsonl"
```

Парсер работает с сохранённым HTML без открытия статей в браузере. Новые ссылки дописываются как события `blog post` в `events_log.jsonl`. Отдельного `articles.jsonl` у этого скрипта нет. Повторный разбор использует журнал для исключения уже известных ссылок.

У захвата и парсинга должен быть один реестр `--sites`: значение `stem` связывает запись реестра с именем MHTML. Пропущенный снимок отмечается в логах и пропускается.

**Проверяйте свежесть снимков.** Если обновление с `--force` не удалось, старый файл остаётся на диске и может попасть в разбор. Сохранённый MHTML также может оказаться страницей ошибки или неполностью загруженным списком. Ошибка отдельного парсера может прервать последующий разбор.

## Планировщик и Telegram-дайджест

### Один полный цикл без постоянного планировщика

Для сбора обеими ветками с записью в общий журнал:

```bash
.venv/bin/python - <<'PY'
from feed import run_scrape_cycle, SOURCES_PATH, ARTICLE_DATE_CACHE_PATH
from utils import DEFAULT_EVENTS_LOG_PATH

run_scrape_cycle(DEFAULT_EVENTS_LOG_PATH, SOURCES_PATH, ARTICLE_DATE_CACHE_PATH)
PY
```

Этот вызов собирает RSS/HTML, затем захватывает и разбирает MHTML, записывает `scraping run complete` и завершает процесс. Он не запускает digest watchdog и сам не публикует дайджест. Если другой экземпляр планировщика уже работает с тем же журналом, его watchdog может увидеть это завершение.

### Постоянный процесс

```bash
.venv/bin/python -u feed.py --force
```

`--force` выполняет цикл сразу, **после чего процесс продолжает работать**. Без этого флага первый сбор ждёт вторника, 09:15 по локальному времени процесса. Часовой пояс задаётся окружением ОС; программа использует `datetime.now()`. При необходимости запускайте с нужным `TZ`, например `TZ=Europe/Belgrade .venv/bin/python -u feed.py`.

При постоянном запуске параллельно работает digest watchdog: раз в час он ищет недавно завершённый цикл, генерирует дайджест за семь дней и отправляет в Telegram. Автопубликация включена самим запуском `feed.py`; отдельного CLI-флага для её отключения нет. Без ключей сбор продолжится, а генерация/отправка завершится ошибкой в логах.

Watchdog рассматривает завершения не старше часа. Его память об отправленном `run_id` не сохраняется при перезапуске процесса; это не гарантия доставки ровно один раз. Для пропущенного дайджеста доступен ручной запуск.

### Поток сбора и публикации

```mermaid
flowchart TD
    Start["feed.py запущен"] --> Scheduler["Планировщик: вторник, 09:15"]
    Scheduler --> Scrape["run_scrape_cycle()"]
    Force["--force при старте"] --> Scrape
    Scrape --> RSS["Сбор RSS/HTML"]
    RSS --> MHTML["Захват и разбор MHTML"]
    MHTML --> Log[("events_log.jsonl<br/>blog post + scraping run complete")]

    Log --> Watchdog["digest_watchdog_loop()<br/>проверка раз в час"]
    Watchdog --> Recent{"Последний сбор<br/>завершён менее часа назад?"}
    Recent -->|нет| Watchdog
    Recent -->|да| Input["Публикации за последние 7 дней"]

    Manual["feed.py --generate"] --> Input
    Input --> LLM["Groq: генерация<br/>по небольшим партиям"]
    LLM --> Complete["Локальная сборка тем<br/>и Featured"]
    Complete --> Telegram["Telegram: корневой пост<br/>и комментарии"]

    style Log fill:#fff3e0,stroke:#e65100
    style Telegram fill:#e3f2fd,stroke:#1565c0
```

Детали разбиения на партии, лимита TPM и обработки неполного ответа показаны в [схеме генерации Groq](llm_integration.md#batch-generation-and-recovery).

### Ручная генерация и отправка

Следующая команда **делает запрос к Groq и публикует сообщения в Telegram**, затем завершается:

```bash
.venv/bin/python feed.py --generate
```

Она читает уже существующий `events_log.jsonl`, выбирает `blog post` за последние семь дней, печатает сгенерированный текст и отправляет его. Нового scraping при этом нет. Проверка ключа Groq также делает запрос к модели. Режима `--dry-run` у этой команды нет; повторный запуск может повторно опубликовать дайджест.

### Работа через Makefile

Из `src/scraping`, с подготовленным `.env`:

```bash
make run-force
make follow
```

| Команда | Действие |
| --- | --- |
| `make run-detach` | Фоновый планировщик; первый цикл по расписанию |
| `make run-force` | Фоновый планировщик; первый цикл сразу |
| `make follow` | Следить за `run.log`; Ctrl+C останавливает только просмотр |
| `make stop` | Остановить PID из `run.pid` и удалить PID-файл |

Обе команды запуска сначала вызывают `stop`, затем сохраняют новый PID. `run.log` при старте перезаписывается. Для другого интерпретатора: `make run-force PYTHON=/absolute/path/to/python`.

## Данные и проверка результата

| Файл / каталог | Кто пишет и зачем |
| --- | --- |
| `$DATA_DIR/events_log.jsonl` | Оркестратор, браузерный захват, MHTML-парсер, Telegram; постоянные события, дедупликация ссылок |
| `$DATA_DIR/runs_journal.jsonl` | Сводки отдельных проходов RSS и MHTML |
| `$DATA_DIR/article_date_cache.json` | Кэш дат HTML-статей; ускоряет повторный обход |
| `$DATA_DIR/mhtml/*.mhtml` | Снимки браузерной ветки при явно заданном пути из примеров |
| `$DATA_DIR/articles.jsonl` | Результат самостоятельного RSS CLI из примера |
| `run.log`, `run.pid` | Фоновые процессы, запущенные через Makefile |
| `profile/` | Постоянный профиль Chromium рядом с `browser_use.py` |

Проверить журнал без сетевых вызовов:

```bash
.venv/bin/python - <<'PY'
import json
import os
from collections import Counter
from pathlib import Path

path = Path(os.environ['DATA_DIR']) / 'events_log.jsonl'
counts = Counter()
if path.exists():
    for line in path.read_text(encoding='utf-8').splitlines():
        if line.strip():
            counts[json.loads(line).get('event', 'unknown')] += 1
print(path)
print(dict(counts))
PY
```

После полного цикла ожидаются события `scraping runned`, `blog post`, `scraping run complete`; браузерный захват добавляет `mhtml_retrieved`, отправка — `tg_message_sent`. Повторный цикл может не дать новых `blog post`, если все ссылки уже известны. Событие завершения **не означает**, что все источники успешны: ошибки отдельных RSS-источников и браузерной ветки логируются, цикл может продолжиться.

Не удаляйте `events_log.jsonl` ради очистки логов: это состояние дедупликации. Сохраняйте его вместе с кэшем при переносе сервиса. Не запускайте несколько писателей с одной директорией данных одновременно.

## Добавление источника

RSS/HTML: добавьте одну JSON-запись в строку `blog_sources.jsonl`, например:

```json
{"name":"Example Blog","url":"https://example.com/blog","feed":"https://example.com/feed.xml","link_pattern":null,"strip_query":true}
```

Для HTML fallback `feed` можно задать `null`. Сверьте формат с существующими строками и проверьте новый источник через `--only "Example Blog"`.

Браузер: добавьте запись в `browser_sites.jsonl` с `stem`, `source`, `parser`. Нужен существующий обработчик из `PARSERS` в `blog_feed_scrapers.py` либо новая функция разбора, зарегистрированная в этом словаре. Одного URL для произвольного сайта недостаточно. Затем выполните захват и разбор с одним реестром.

## Страницы из Markdown-списка: explore

Создайте, например, `$DATA_DIR/reading_list.md` с Markdown-ссылками вида `[Название](https://example.com/article)`, затем:

```bash
.venv/bin/python browser_use.py \
  --scenario explore \
  --input "$DATA_DIR/reading_list.md" \
  --output-dir "$DATA_DIR/md_docs" \
  --headless
```

На выходе — `.md` с заголовком и видимым текстом `document.body.innerText`. Это не точное преобразование HTML в Markdown. Повторяющиеся URL исключаются; ссылки на GitHub и LinkedIn отфильтровываются. Существующие выходные файлы пропускаются; `--force` относится к сценарию `feed`, а не к `explore`.

## Корпус документации Nebius и Tavily

Эти утилиты работают с **заранее сохранённым MHTML документации**. Для начала сохраните нужную страницу как MHTML в Chromium и положите её, например, в `$DATA_DIR/docs/nebius.mhtml` или `$DATA_DIR/docs/tavily.mhtml`. Обычный HTML с переименованным расширением не заменяет MHTML.

```bash
mkdir -p "$DATA_DIR/docs"
```

Nebius — извлечь ссылки и затем скачать страницы:

```bash
.venv/bin/python scrape_nebius.py --input "$DATA_DIR/docs/nebius.mhtml" --max-depth 1
.venv/bin/python scrape_nebius.py --input "$DATA_DIR/docs/nebius.jsonl" --download
```

Tavily:

```bash
.venv/bin/python scrape_tavily.py --input "$DATA_DIR/docs/tavily.mhtml" --max-depth 1
.venv/bin/python scrape_tavily.py --input "$DATA_DIR/docs/tavily.jsonl" --download
```

Первый этап создаёт индекс `.jsonl` рядом с MHTML и может делать HTTP-запросы при обходе подразделов. `--max-depth` управляет глубиной обнаружения ссылок. Второй скачивает HTML в подкаталоги по разделам рядом с индексом и обновляет в нём `local_path`. Существующие HTML используются повторно.

Это специализированные парсеры структуры документации, а не универсальные crawlers. Имя `scrape_tavily.py` не означает использование Tavily API: скрипт читает MHTML и загружает страницы через HTTP, ключ Tavily ему не требуется.

## Серверное развёртывание

Локальный `src/scraping/.env` для целей деплоя должен также содержать:

```dotenv
SSH_KEY=/absolute/path/to/private_key
DEPLOY_USERNAME=your_user
PROD_HOST=your_host
```

Порядок ручного развёртывания из `src/scraping`:

1. `make setup` — копирует scraping requirements на сервер, устанавливает системные библиотеки через `sudo apt-get`, **пересоздаёт серверное `.venv`** и устанавливает Python-зависимости. На сервере нужен доступный `uv`.
2. `make deploy` — копирует код, реестры и Makefile в `/home/<DEPLOY_USERNAME>/blogfeed`. Окружение эта цель не обновляет.
3. `make connect` — открывает shell в этой директории на сервере. Здесь создайте серверный `.env` с ключами, каналом и `DATA_DIR`; локальный `.env` автоматически не копируется.
4. На сервере выполните `make run-force`, затем `make follow`.

На сервере рабочая директория — уже `blogfeed`, а не `src/scraping`. `make deploy` не переносит накопленные данные, браузерный профиль или WikiArt. `make pull-worker-logs` копирует с сервера три файла состояния в локальный `src/scraping/data` и может заменить одноимённые локальные файлы. У цели жёстко задан серверный подкаталог `data`, поэтому для другого `DATA_DIR` потребуется отдельное копирование.

### Перезапуск worker после `make deploy`

Цели `run-force` и `run-detach` в `Makefile` сами вызывают `stop` (останавливают процесс по `run.pid`) перед новым стартом:

1. Локально из `src/scraping`:
   * Если менялся `requirements.txt` — сначала выполните `make setup`, чтобы обновить серверное `.venv`.
   * Выполните `make deploy`, затем `make connect` (откроет shell в `~/blogfeed`).
2. На сервере в `~/blogfeed`:
   * При появлении новых переменных окружения (например, `GROQ_API_KEY`, `GRAFANA_LOGS_TOKEN`) добавьте их в серверный `.env`.
   * На всякий случай проверьте, нет ли процесса без `run.pid`: `pgrep -af feed.py`.
   * Перезапустите worker: `make run-force` (сразу выполнит цикл скрейпинга + дайджест) или `make run-detach` (запустит ожидание следующего вторника 09:15).
   * Проверьте лог запуска: `make follow` (`Ctrl+C` завершает только просмотр, не сам worker).

## Диагностика

| Симптом | Проверка / действие |
| --- | --- |
| `No rule to make target '.env'` | Создайте `src/scraping/.env`; запускайте локальный Makefile из этой директории |
| `ModuleNotFoundError` | Установите `src/scraping/requirements.txt` в то окружение, чей Python используете |
| Chromium не запускается на сервере | Используйте `--headless`; проверьте загрузку бинарника и системные библиотеки из `make setup` |
| Ошибка блокировки браузерного профиля | Остановите другой процесс с тем же `profile/` |
| Нет новых публикаций | Проверьте точное имя `--only`, фильтр дат, журнал дедупликации и ошибки источников |
| MHTML не найден | Одинаковые `--output-dir` захвата и `--mhtml-dir` парсера; одинаковый реестр `--sites` |
| В логах предупреждение `GROQ_API_KEY is not set` | Ключ нужен для дайджеста; самостоятельный сбор может работать без него |
| Telegram 401 / 403 | Проверьте токен, `CHANNEL_ID`, права бота и доступ к каналу |
| Ничего не публикуется автоматически | Проверьте `scraping run complete`, часовое окно watchdog и ошибки Groq/Telegram |
| `CloakBrowser needs a license key` | Получите и сохраните ключ: [Лицензия CloakBrowser](#лицензия-cloakbrowser) |
| `ImportError: cannot import name 'LoggingHandler' from 'opentelemetry.sdk._logs'` | `opentelemetry-sdk` ≥ 1.46 перенёс обработчик в `opentelemetry-instrumentation-logging`. Обновите `metrics.py` и переустановите `requirements.txt` |
| Grafana пустая | Проверьте экспортные переменные и [инструкцию дашборда](../grafana/README.md); журналы локальных файлов доступны независимо от Grafana |

Детали архитектуры и дедупликации — в [blogposts.md](blogposts.md). Генерация дайджеста через Groq — в [llm_integration.md](llm_integration.md). План возможных изменений — в [refactoring_plan.md](refactoring_plan.md); он не заменяет параметры работающих CLI.
