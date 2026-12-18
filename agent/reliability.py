import asyncio
import json
from contextlib import contextmanager
from email.utils import parsedate_to_datetime
from time import monotonic, time

import httpx

from agent.embeddings import CONFIG, tokenizer
from agent.telemetry import failed, safe_json, trace_id, traced, tracer


SETTINGS = CONFIG['agent']


class AgentLimit(Exception):
    pass


class RequestBudget:
    def __init__(self, started=None):
        self.started = monotonic() if started is None else started
        self.deadline = self.started + SETTINGS['request_timeout_seconds']
        self.finished = None
        self.ttft_ms = None
        self.trace_id = trace_id()
        self.state = 'running'
        self.reason = None
        self.attempts = []
        self.input_bytes = 0
        self.reserved_output_tokens = 0
        self.http_attempts = 0
        self.tool_calls = 0
        self.retries = 0

    @contextmanager
    def model_attempt(self, payload, retry=False):
        serialized = json.dumps(payload, ensure_ascii=False)
        size = len(serialized.encode('utf-8'))
        output_limit = payload['max_tokens']
        if len(self.attempts) >= SETTINGS['max_llm_calls']:
            raise AgentLimit('Достигнут лимит вызовов LLM')
        if self.input_bytes + size > SETTINGS['max_total_input_bytes']:
            raise AgentLimit('Достигнут общий лимит входа LLM')
        if self.reserved_output_tokens + output_limit > SETTINGS['max_total_output_tokens']:
            raise AgentLimit('Достигнут общий лимит вывода LLM')

        self.input_bytes += size
        self.reserved_output_tokens += output_limit
        self.retries += int(retry)
        record = {
            'input_bytes': size,
            'max_output_tokens': output_limit,
            'estimated_input_tokens': len(tokenizer().encode(serialized).ids),
            'output': '',
            'usage': None,
            'state': 'completed',
            'retry': retry,
            'ttft_ms': None,
        }
        self.attempts.append(record)
        started = monotonic()
        record['started'] = started
        span = tracer.start_span('llm.call', attributes={
            'llm.model': payload.get('model', ''),
            'llm.prompt.version': SETTINGS['prompt_version'],
            'agent.config.version': SETTINGS['version'],
            'llm.temperature': SETTINGS['temperature'],
            'llm.max_tokens': output_limit,
            'llm.stream': payload.get('stream', False),
            'llm.retry': retry,
            'llm.input': safe_json({'messages': payload['messages'], 'tools': payload.get('tools', [])}),
        })
        try:
            yield record
        except BaseException as error:
            record['state'] = 'cancelled' if isinstance(error, (asyncio.CancelledError, GeneratorExit)) else 'error'
            record['error'] = type(error).__name__
            failed(span, error)
            raise
        finally:
            record['duration_ms'] = (monotonic() - started) * 1000
            record.pop('started')
            usage = record.pop('usage') or {}
            output = record.pop('output')
            reported_input = usage.get('prompt_tokens')
            reported_output = usage.get('completion_tokens')
            record['input_tokens'] = reported_input if isinstance(reported_input, int) else record['estimated_input_tokens']
            record['output_tokens'] = reported_output if isinstance(reported_output, int) else len(tokenizer().encode(output, add_special_tokens=False).ids)
            record['token_source'] = 'provider' if isinstance(reported_input, int) and isinstance(reported_output, int) else 'estimated'
            record['usage_incomplete'] = record['state'] != 'completed' and record['token_source'] == 'estimated'
            pricing = CONFIG['pricing']
            record['cost'] = (record['input_tokens'] * pricing['input_per_million'] + record['output_tokens'] * pricing['output_per_million']) / 1_000_000 if pricing['enabled'] else None
            span.set_attributes({
                'llm.output': safe_json(output), 'llm.state': record['state'],
                'llm.input_tokens': record['input_tokens'], 'llm.output_tokens': record['output_tokens'],
                'llm.token_source': record['token_source'], 'llm.usage_incomplete': record['usage_incomplete'],
                'llm.duration_ms': record['duration_ms'], 'llm.ttft_available': record['ttft_ms'] is not None,
            })
            if record['ttft_ms'] is not None:
                span.set_attribute('llm.ttft_ms', record['ttft_ms'])
            if 'http_status' in record:
                span.set_attribute('http.response.status_code', record['http_status'])
            if record.get('response_model'):
                span.set_attribute('llm.response_model', record['response_model'])
            if record.get('provider'):
                span.set_attribute('llm.provider', record['provider'])
            if record['cost'] is None:
                span.set_attribute('llm.cost_unavailable_reason', 'Provider pricing is not configured')
            else:
                span.set_attributes({
                    'llm.cost': record['cost'], 'llm.cost.currency': pricing['currency'],
                    'llm.cost.date': pricing['date'], 'llm.cost.source': pricing['source'],
                })
            span.end()

    def http_attempt(self, retry=False):
        if self.http_attempts >= SETTINGS['max_http_attempts']:
            raise AgentLimit('Достигнут лимит HTTP-вызовов инструментов')
        self.http_attempts += 1
        self.retries += int(retry)

    def metrics(self):
        input_tokens = sum(record['input_tokens'] for record in self.attempts)
        output_tokens = sum(record['output_tokens'] for record in self.attempts)
        incomplete = any(record['usage_incomplete'] for record in self.attempts)
        pricing = CONFIG['pricing']
        cost = None
        if pricing['enabled']:
            cost = (input_tokens * pricing['input_per_million'] + output_tokens * pricing['output_per_million']) / 1_000_000
        return {
            'llm_calls': len(self.attempts), 'tool_calls': self.tool_calls,
            'http_attempts': self.http_attempts, 'retries': self.retries,
            'input_bytes': self.input_bytes, 'reserved_output_tokens': self.reserved_output_tokens,
            'input_tokens': input_tokens, 'output_tokens': output_tokens,
            'usage_estimated': any(record['token_source'] == 'estimated' for record in self.attempts),
            'usage_incomplete': incomplete, 'cost': cost,
            'pricing': dict(pricing) if pricing['enabled'] else None,
            'cost_unavailable_reason': None if pricing['enabled'] else 'Provider pricing is not configured',
            'duration_ms': ((self.finished if self.finished is not None else monotonic()) - self.started) * 1000,
            'ttft_ms': self.ttft_ms, 'trace_id': self.trace_id, 'state': self.state, 'reason': self.reason,
            'llm_attempts': self.attempts,
        }


async def wait_retry(error, attempt, budget):
    if isinstance(error, httpx.HTTPStatusError):
        status = error.response.status_code
        retryable = status == 429 or 500 <= status < 600
        retry_after = error.response.headers.get('Retry-After')
    else:
        retryable = isinstance(error, httpx.TransportError)
        retry_after = None
    if not retryable or attempt >= SETTINGS['max_retries']:
        raise error

    delay = SETTINGS['retry_base_seconds'] * 2 ** attempt
    if retry_after:
        try:
            delay = max(delay, float(retry_after))
        except ValueError:
            try:
                delay = max(delay, parsedate_to_datetime(retry_after).timestamp() - time())
            except (TypeError, ValueError, OverflowError):
                pass
    if monotonic() + delay >= budget.deadline:
        raise AgentLimit('Нет времени на повтор в пределах общего срока запроса') from error
    with traced('retry.wait', {'retry.delay_seconds': delay, 'retry.error': type(error).__name__, 'retry.number': attempt + 1}):
        await asyncio.sleep(delay)
