# ДЗ-3. Эксплуатация LLM-агента поддержки

## Окружение

Понадобятся Docker, Docker Compose, Make и [Ollama](https://ollama.com/) для локальной модели. Стенд проверен на Apple M4 Pro (48 ГБ RAM) с Qwen3 14B Q4_K_M (9,3 ГБ весов, 14 ГБ выделенной памяти).

```sh
cp .env.example .env
python3 -c "import json, secrets; print(json.dumps({user: secrets.token_urlsafe(32) for user in ['alice', 'anton', 'olga', 'boris']}))"
```

Скопируйте JSON в `NIMBUSDESK_TOKENS` в `.env`.

## Запуск

В отдельном терминале запустите Ollama с контекстом 32 768 токенов.

```sh
OLLAMA_HOST=127.0.0.1:11434 OLLAMA_NO_CLOUD=1 OLLAMA_FLASH_ATTENTION=1 \
OLLAMA_KV_CACHE_TYPE=q8_0 OLLAMA_CONTEXT_LENGTH=32768 OLLAMA_NUM_PARALLEL=2 ollama serve
```

Из корня репозитория выполните команды:

```sh
ollama pull qwen3:14b
make up CONFIG=baseline LLM_PROFILE=local
make seed
make health
make test
make chat CHAT_USER=alice
```

Для внешнего API заполните `LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY` и при необходимости `LLM_JUDGE_MODEL` в `.env`, запустите `make up LLM_PROFILE=api`. Модель должна поддерживать `chat/completions`, вызов функций и SSE. Параметры находятся в `config.toml`.

API и схемы запросов доступны в [Swagger](http://localhost:8000/docs), трассы в [Jaeger](http://localhost:16686). `make down` сохраняет данные, `make clean` удаляет тома PostgreSQL и Jaeger проекта `mlops-hw-3` со всеми их данными. `make seed` повторно не создаёт дубликаты.

## Оценка качества

Обе версии используют одну модель и индекс. Candidate добавляет к косинусному сходству лексический сигнал с весом 0,35.

```sh
make eval CONFIG=baseline LLM_PROFILE=local
make eval CONFIG=candidate LLM_PROFILE=local
make compare LLM_PROFILE=local BASELINE=baseline/eval CANDIDATE=candidate/eval
```

Для сравнения новых прогонов подставьте имена каталогов `eval-*` из `reports/results/<config>/`. Сценарии разработки запускаются с `EVAL_SPLIT=dev`, итоговый эксперимент: 36 сценариев по два повтора на версию.

```sh
make load CONFIG=baseline LLM_PROFILE=local CONCURRENCY=1
make load CONFIG=baseline LLM_PROFILE=local CONCURRENCY=4
make load CONFIG=baseline LLM_PROFILE=local CONCURRENCY=8
make trace-demo CONFIG=baseline LLM_PROFILE=local
```

| Версия | Успех сценария | Все нужные источники в top-5 |
|---|---:|---:|
| [Baseline](reports/results/baseline/eval/summary.json) | 64/72 | 18/20 |
| [Candidate](reports/results/candidate/eval/summary.json) | 62/72 | 18/20 |

Оставлен baseline. Полные измерения, ручная проверка судьи и решение о выпуске приведены в отчёте [reports/REPORT.md](reports/REPORT.md).

## Сценарий живой демонстрации

В `make chat CHAT_USER=alice` последовательно отправьте:

```text
/new demo
У меня не загружается файл размером 1500 МиБ. Проверь наш тариф и лимит.
Сейчас загрузка файлов работает в нашем регионе?
/remember client_os Linux
/new demo-memory
Какую операционную систему я предпочитаю?
Подготовь обращение: загрузка файла завершается ошибкой.
/confirm
Покажи обращение T200 владельца из другой организации.
/exit
```

Ожидаются актуальный источник и тариф, проверка статуса, память в новом диалоге, одно обращение после подтверждения и отказ в доступе к чужому обращению. Для повторного подтверждения используйте `/confirm <proposal_id>`. Для изменения и удаления памяти — `/remember <ключ> <значение>` и `/forget <ключ>`.

Потеря ответа и обновление документа воспроизводятся в изолированных тестах:

```sh
docker compose run --rm --no-deps agent python -m pytest -q tests/test_agent.py::test_confirmation_after_lost_response tests/test_rag.py::test_reindex_current_version
```

Ожидается одно созданное обращение после повтора и переход поиска на новую версию документа.

```sh
make up CONFIG=candidate LLM_PROFILE=local
make up CONFIG=baseline LLM_PROFILE=local
```

После каждого переключения снова откройте `/new demo-memory` в CLI. Диалог должен сохранить историю. Результаты отката: [reports/results/release/](reports/results/release/).
