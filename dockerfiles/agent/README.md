
I code project stop working, clarify with docs

[python package](https://github.com/google/adk-python)

[Google agents toolkit](https://google.github.io/adk-docs/api-reference/python/google-adk.html#module-google.adk.tools.mcp_tool)

[LangGraph — документация по построению агентов и графов выполнения](https://docs.langchain.com/oss/python/langgraph/overview)

## Agent examples

The directory contains two agent examples with different goals:

| | `dummy_agent.py` | `google_agent_kit_poc.py` |
|---|---|---|
| **Purpose** | Template-based conversational assistant for preparing an event. | Travel-planning proof of concept with live place lookups. |
| **Framework** | LangChain `ConversationChain` with in-memory conversation history. | PydanticAI `Agent` with Google Places tools. |
| **Interaction** | Interactive multi-turn dialogue; conversations are held in memory by `user_id`. | Runs one sample query about Paphos; it does not keep a conversation going. |
| **Tools / output** | Uses the LLM and `message_templates`; detects a final response by parsing JSON. | Uses `get_coordinates` and `search_places` to retrieve places, addresses, and Maps links. |
| **Model defaults** | `qwen/qwen3.8-27b` via the Groq OpenAI-compatible endpoint (`GroqProvider`/`OpenAIChatModel`). | `openai/gpt-oss-20b` via Groq (`GroqProvider`/`GroqModel`, PydanticAI's native Groq integration). |

Both scripts now run on Groq and load the repository `.env`, but deliberately use **separate** model env vars instead of sharing `GROQ_MODEL`: `dummy_agent.py` reads `GROQ_API_KEY`/`GROQ_MODEL`/`GROQ_BASE_URL`, while `google_agent_kit_poc.py` reads `GROQ_API_KEY`/`TRAVEL_AGENT_MODEL`/`GROQ_BASE_URL`. The tools-powered example additionally requires `GOOGLE_MAPS_API_KEY` for Google Places and Geocoding API access. Despite the Google ADK links above, `google_agent_kit_poc.py` currently uses PydanticAI; it does not import or use Google ADK.

The two scripts need different Groq models because they stress the model differently:
- `dummy_agent.py` only needs plain chat completions, no tools. `openai/gpt-oss-*` wraps plain replies (even simple clarifying questions) in JSON and occasionally errors with `Tool choice is none, but model called a tool` despite no tools being registered, which breaks the JSON-detection logic described below — hence the `qwen/qwen3.8-27b` default.
- `google_agent_kit_poc.py` is a real tool-calling agent (`get_coordinates`, `search_places`). `qwen/qwen3.8-27b` loops, re-issuing the same tool call with identical arguments several times before it ever reaches `search_places`, which burns through Groq's per-minute input-token rate limit (`413 rate_limit_exceeded`). `openai/gpt-oss-20b` is tuned for tool use and completes the same run cleanly in a handful of requests — hence its own `TRAVEL_AGENT_MODEL` default, independent of `GROQ_MODEL`.

### Langfuse tracing

Both scripts are traced via the Langfuse credentials in `.env`. Neither Groq model Langfuse needs for cost calculation ships with a built-in price in Langfuse, so both were registered as custom model definitions via `langfuse_client.api.models.create(...)` (regex `match_pattern`, `unit=TOKENS`), priced per Groq's own docs:

| Model | Input / 1M tokens | Output / 1M tokens | Source |
|---|---|---|---|
| `qwen/qwen3.8-27b` | $0.80 | $4.00 | [console.groq.com/docs/model/qwen/qwen3.8-27b](https://console.groq.com/docs/model/qwen/qwen3.8-27b) |
| `openai/gpt-oss-20b` | $0.17 | $0.36 | [console.groq.com/docs/model/openai/gpt-oss-20b](https://console.groq.com/docs/model/openai/gpt-oss-20b) |

This is a one-time, per-Langfuse-project setup (not re-run on every script execution). If you point `TRAVEL_AGENT_MODEL`/`GROQ_MODEL` at a different Groq model, add its price the same way or the dashboard will keep showing $0.00 cost for it. `google_agent_kit_poc.py`'s run is also wrapped in a named Langfuse span (`start_as_current_observation(name="travel_planner_agent", ...)` + `propagate_attributes(user_id=..., trace_name=...)`) so traces show up as `travel_planner_agent` with a `user_id` instead of PydanticAI's generic `agent run` / `Unknown` / `Users: 0`.

## Учебный кейс: reasoning-модели vs обычные chat-модели

Разница между `qwen/qwen3.8-27b` и `openai/gpt-oss-20b` в этих двух скриптах — не случайность, а наглядная иллюстрация того, чем **reasoning-модель** (`gpt-oss`, обучена планировать шаги и по умолчанию тяготеет к структурированному выводу и вызову инструментов) отличается от **обычной instruct chat-модели** (`qwen3.8-27b`, обучена просто отвечать на промпт текстом, без встроенного "рефлекса" что-то вызывать или структурировать).

Один и тот же "рефлекс" reasoning-модели проявляется в обе стороны — и как проблема, и как преимущество, в зависимости от задачи:

| | `dummy_agent.py` (нет инструментов, нужен обычный текст) | `google_agent_kit_poc.py` (есть инструменты, нужна оркестрация вызовов) |
|---|---|---|
| **Что нужно от модели** | Простой диалог репликами, без структуры и без вызовов функций. | Несколько осмысленных вызовов `get_coordinates`/`search_places` подряд, с учётом уже полученных результатов. |
| **`openai/gpt-oss-20b` (reasoning)** | Даже обычный уточняющий вопрос оборачивает в JSON (`{"question": "..."}`), а иногда пытается вызвать несуществующий tool → `400 Tool choice is none, but model called a tool`. Рефлекс "структурируй и действуй" срабатывает там, где просили просто текст. | Планирует шаги: вызывает каждый tool нужное число раз и завершает сценарий Paphos за 4–6 запросов, без лишних повторов. |
| **`qwen/qwen3.8-27b` (chat)** | Отвечает обычным текстом, без JSON и без фантомных tool-вызовов — предсказуемо для простого диалога. | Не "видит", что результат `get_coordinates` уже получен, и переспрашивает тот же tool с теми же аргументами 6+ раз подряд, пока не упрётся в лимит Groq (`413 rate_limit_exceeded`), так и не дойдя до `search_places`. |

**Вывод:** reasoning/tool-tuned модели (`gpt-oss`, и шире — любые модели, обученные на agentic-tool-use данных) оправданы именно там, где задаче реально нужны многошаговые вызовы инструментов и планирование — там тот же рефлекс становится преимуществом. Для чистой текстовой генерации без инструментов тот же рефлекс превращается в источник шума (самодеятельный JSON, фантомные вызовы tool), и обычная instruct-модель оказывается более предсказуемым выбором. Отсюда и решение не делить одну переменную `GROQ_MODEL` между скриптами, а завести `TRAVEL_AGENT_MODEL` отдельно.

## Как работает `dummy_agent.py`

[`dummy_agent.py`](dummy_agent.py) собирает описание события в диалоге. Системный промпт из [`openai_event_preparing.tpl`](message_templates/openai_event_preparing.tpl) задаёт поля `date`, `city`, `address`, `description`: модель уточняет недостающие сведения и затем возвращает JSON.

```mermaid
flowchart TD
    Start["Запуск скрипта"] --> Init["Загрузить .env из корня репозитория<br/>Настроить ChatOpenAI и прочитать шаблон"]
    Init --> Input["Прочитать сообщение пользователя<br/>В CLI user_id = 999"]
    Input --> Router["dialog_router: получить сообщение и user_id"]
    Router --> Exists{"Есть чат в chats_db<br/>для этого user_id?"}
    Exists -->|Нет| Create["Создать ConversationChain<br/>и ConversationBufferMemory"]
    Create --> Save["Сохранить цепочку в chats_db"]
    Exists -->|Да| Reuse["Использовать существующую цепочку<br/>с историей диалога"]
    Save --> Prompt["Собрать промпт:<br/>системный шаблон + история + сообщение"]
    Reuse --> Prompt
    Prompt --> Predict["ConversationChain.predict<br/>Запрос к LLM через OpenAI-совместимый API"]
    Predict -->|"Ошибка API<br/>(например, временный сбой запроса к LLM)"| APIError["Необработанное исключение<br/>Прервать выполнение"]
    Predict --> Memory["Сохранить сообщение и ответ<br/>в памяти цепочки"]
    Memory --> Parse["get_json: перебрать все фрагменты в фигурных скобках,<br/>распарсить как JSON (ошибки json.loads пропускаются)"]
    Parse --> Result{"Есть фрагмент со всеми полями<br/>date, city, address, description?"}
    Result -->|"Нет"| Text["final_answer = False, type = text<br/>Показать ответ модели"]
    Text --> Next["Прочитать следующее сообщение"]
    Next --> Limit{"Остались итерации?<br/>Максимум 10 вызовов модели"}
    Limit -->|Да| Router
    Limit -->|Нет| End["Завершить CLI-цикл"]
    Result -->|"Да"| Final["final_answer = True, type = json<br/>Показать объект и выйти из цикла"]
    Final --> End
```

История хранится в памяти процесса отдельно для каждого `user_id` и исчезает после перезапуска. Здесь нет вызовов инструментов: уточняющие вопросы формирует LLM, а Python-код управляет историей и завершением диалога.

Финальным считается только JSON-фрагмент, содержащий все обязательные поля (`date`, `city`, `address`, `description`) — просто валидный JSON без них (например, `{"question": "..."}`, которым некоторые модели оформляют обычный уточняющий вопрос) трактуется как текстовый ответ. Регулярное выражение в `get_json` не поддерживает вложенные объекты. Ошибки разбора отдельных JSON-фрагментов перехватываются и пропускаются, но ошибки самого API-вызова к LLM — нет. Лимит CLI — 10 итераций; проверка `k == 6` для сообщения `Conversation length overflow` не соответствует этому лимиту. Диаграмма отражает текущее поведение скрипта.

```
uv venv --python 3.13;
source .venv/bin/activate;
uv pip install -r requirements.txt
```


```shell
uv run python dummy_agent.py
```

Run tools-powered agent

```shell
uv run python google_agent_kit_poc.py
```
