COMPOSE ?= $(shell docker compose version >/dev/null 2>&1 && echo 'docker compose' || echo 'docker-compose')
CONFIG ?= baseline
LLM_PROFILE ?= api
CONCURRENCY ?= 4
EVAL_SPLIT ?= all
EVAL_REPEATS ?= 2
EVAL_LIMIT ?=
EVAL_CASES ?=
CHAT_USER ?= alice

export LLM_PROFILE
ifeq ($(LLM_PROFILE),local)
export LLM_BASE_URL := http://host.docker.internal:11434/v1
export LLM_MODEL := qwen3:14b
export LLM_JUDGE_MODEL := qwen3:14b
export LLM_API_KEY :=
endif

.PHONY: up health seed test chat rebuild-memory trace-demo eval retrieval compare load down clean

up:
	CONFIG=$(CONFIG) $(COMPOSE) up --build -d --wait

health:
	$(COMPOSE) exec -T agent python tools/health.py

chat:
	$(COMPOSE) exec agent python -m agent.cli --user '$(CHAT_USER)'

seed:
	$(COMPOSE) up -d --wait postgres
	$(COMPOSE) run --rm --build --no-deps nimbusdesk python -m nimbusdesk.seed
	$(COMPOSE) run --rm --build --no-deps agent python -m agent.rag

test:
	$(COMPOSE) up -d --wait postgres
	$(COMPOSE) run --rm --build --no-deps agent python tools/validate_data.py
	$(COMPOSE) run --rm --no-deps -e OTEL_EXPORTER_OTLP_ENDPOINT= agent python -m pytest -q

rebuild-memory:
	$(COMPOSE) exec -T agent python -m agent.memory

trace-demo:
	$(COMPOSE) up -d --wait postgres jaeger
	mkdir -p reports/traces
	$(COMPOSE) run --rm --build --no-deps -v '$(CURDIR)/reports/traces:/traces' agent python -m tools.trace_demo /traces

eval:
	$(COMPOSE) up -d --wait postgres jaeger
	mkdir -p reports/results
	CONFIG=$(CONFIG) $(COMPOSE) run --rm --build --no-deps -e SOURCE_COMMIT=$$(git rev-parse HEAD) -v '$(CURDIR)/reports/results:/results' agent python -m tools.eval /results/$(CONFIG)/eval-$$(date -u +%Y%m%dT%H%M%SZ) --split $(EVAL_SPLIT) --repeats $(EVAL_REPEATS) $(if $(EVAL_LIMIT),--limit $(EVAL_LIMIT),) $(foreach CASE,$(EVAL_CASES),--case-id $(CASE))

retrieval:
	$(COMPOSE) up -d --wait postgres
	mkdir -p reports/results
	CONFIG=$(CONFIG) $(COMPOSE) run --rm --build --no-deps -e SOURCE_COMMIT=$$(git rev-parse HEAD) -v '$(CURDIR)/reports/results:/results' agent python -m tools.eval /results/$(CONFIG)/retrieval-$$(date -u +%Y%m%dT%H%M%SZ) --split $(EVAL_SPLIT) --retrieval-only

compare:
	$(COMPOSE) run --rm --no-deps -v '$(CURDIR)/reports/results:/results' agent python -m tools.compare '/results/$(BASELINE)/summary.json' '/results/$(CANDIDATE)/summary.json'

load:
	$(COMPOSE) up -d --wait postgres jaeger
	mkdir -p reports/results
	CONFIG=$(CONFIG) $(COMPOSE) run --rm --build --no-deps -e SOURCE_COMMIT=$$(git rev-parse HEAD) -v '$(CURDIR)/reports/results:/results' agent python -m tools.load /results/$(CONFIG)/load-$(CONCURRENCY)-$$(date -u +%Y%m%dT%H%M%SZ) --concurrency $(CONCURRENCY)

down:
	$(COMPOSE) down

clean:
	$(COMPOSE) down --volumes

