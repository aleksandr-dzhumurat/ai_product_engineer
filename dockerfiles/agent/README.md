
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
| **Model defaults** | `google/gemma-3-27b-it` via the Token Factory endpoint. | `Qwen/Qwen3-32B-fast` via the Nebius Studio endpoint. |

Both scripts load the repository `.env` and allow model and endpoint overrides through environment variables. The tools-powered example requires `GOOGLE_MAPS_API_KEY` for Google Places and Geocoding API access. Despite the Google ADK links above, `google_agent_kit_poc.py` currently uses PydanticAI; it does not import or use Google ADK.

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
    Predict --> Memory["Сохранить сообщение и ответ<br/>в памяти цепочки"]
    Memory --> Parse["get_json: найти первый фрагмент в фигурных скобках<br/>и вызвать json.loads"]
    Parse --> Result{"Результат разбора"}
    Result -->|"Фрагмент не найден"| Text["final_answer = False, type = text<br/>Показать ответ модели"]
    Text --> Next["Прочитать следующее сообщение"]
    Next --> Limit{"Остались итерации?<br/>Максимум 10 вызовов модели"}
    Limit -->|Да| Router
    Limit -->|Нет| End["Завершить CLI-цикл"]
    Result -->|"JSON успешно разобран"| Final["final_answer = True, type = json<br/>Показать объект и выйти из цикла"]
    Final --> End
    Result -->|"Ошибка json.loads"| Error["Необработанное исключение<br/>Прервать выполнение"]
```

История хранится в памяти процесса отдельно для каждого `user_id` и исчезает после перезапуска. Здесь нет вызовов инструментов: уточняющие вопросы формирует LLM, а Python-код управляет историей и завершением диалога.

Финальным считается любой успешно разобранный JSON-фрагмент: код не проверяет наличие обязательных полей. Регулярное выражение в `get_json` не поддерживает вложенные объекты, а ошибки JSON и API не перехватываются. Лимит CLI — 10 итераций; проверка `k == 6` для сообщения `Conversation length overflow` не соответствует этому лимиту. Диаграмма отражает текущее поведение скрипта.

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
