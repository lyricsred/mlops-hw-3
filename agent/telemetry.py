import asyncio
import json
import os
import re
from contextlib import contextmanager
from time import monotonic
from uuid import uuid4

from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.trace import Status, StatusCode


provider = TracerProvider(resource=Resource.create({'service.name': 'nimbusdesk-agent'}))
endpoint = os.environ.get('OTEL_EXPORTER_OTLP_ENDPOINT', '').rstrip('/')
if endpoint:
    provider.add_span_processor(BatchSpanProcessor(
        OTLPSpanExporter(endpoint=endpoint + '/v1/traces', timeout=3),
        schedule_delay_millis=200,
    ))
tracer = provider.get_tracer('nimbusdesk.agent')


def safe_json(value):
    raw = json.dumps(value, ensure_ascii=False)
    secrets = [os.environ.get('LLM_API_KEY'), os.environ.get('DATABASE_URL')]
    try:
        secrets.extend(json.loads(os.environ.get('NIMBUSDESK_TOKENS') or '{}').values())
    except (ValueError, AttributeError):
        pass
    for secret in secrets:
        if secret:
            raw = raw.replace(secret, '[REDACTED]')
            raw = raw.replace(json.dumps(secret, ensure_ascii=False)[1:-1], '[REDACTED]')
    return re.sub(r'(?i)bearer\s+[^\s"\\]+', 'Bearer [REDACTED]', raw)


def trace_id():
    context = trace.get_current_span().get_span_context()
    return f'{context.trace_id:032x}' if context.is_valid else None


def failed(span, error):
    span.set_attribute('error.type', type(error).__name__)
    span.set_status(Status(StatusCode.ERROR))


@contextmanager
def traced(name, attributes=None):
    with tracer.start_as_current_span(
        name, attributes=attributes, record_exception=False, set_status_on_exception=False,
    ) as span:
        try:
            yield span
        except BaseException as error:
            failed(span, error)
            raise


class RequestTracingMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        path = scope.get('path', '')
        if scope['type'] != 'http' or not path.startswith(('/dialogs/', '/memory/')):
            await self.app(scope, receive, send)
            return

        state = scope.setdefault('state', {})
        started = state['started'] = monotonic()
        request_id = state['request_id'] = uuid4().hex
        method = scope['method']
        operation = 'memory' if path.startswith('/memory/') else 'confirmation' if path.endswith('/confirm') else 'message' if method == 'POST' else 'history'
        status = None
        ttft = None
        fragments = 0
        delivery = None
        with traced('agent.request', {
            'agent.request_id': request_id, 'agent.operation': operation, 'http.request.method': method,
        }) as root:
            async def observed_send(message):
                nonlocal status, ttft, fragments, delivery
                await send(message)
                if message['type'] == 'http.response.start':
                    status = message['status']
                    delivery = tracer.start_span('response.delivery')
                elif message['type'] == 'http.response.body':
                    body = message.get('body', b'')
                    budget = state.get('budget')
                    if body.startswith(b'event: text\n'):
                        fragment = json.loads(body.split(b'\ndata: ', 1)[1])['text']
                        if fragment.strip():
                            fragments += 1
                            if ttft is None:
                                ttft = (monotonic() - started) * 1000
                                if budget:
                                    budget.ttft_ms = ttft
                                root.add_event('first_text', {'ttft_ms': ttft})
                    if not message.get('more_body', False) and budget:
                        budget.finished = monotonic()

            interrupted = False
            try:
                await self.app(scope, receive, observed_send)
            except BaseException as error:
                interrupted = isinstance(error, asyncio.CancelledError) or type(error).__name__ == 'ClientDisconnect'
                raise
            finally:
                budget = state.get('budget')
                outcome = budget.state if budget and budget.state != 'running' else 'cancelled' if interrupted else 'error' if status is None or status >= 400 else 'completed'
                root.set_attribute('agent.state', outcome)
                root.set_attribute('agent.duration_ms', (monotonic() - started) * 1000)
                root.set_attribute('agent.ttft_available', ttft is not None)
                if status is not None:
                    root.set_attribute('http.response.status_code', status)
                if ttft is not None:
                    root.set_attribute('agent.ttft_ms', ttft)
                if budget:
                    if budget.state == 'running':
                        budget.state = outcome
                    if budget.finished is None:
                        budget.finished = monotonic()
                    root.set_attribute('agent.metrics', safe_json(budget.metrics()))
                    if budget.reason:
                        root.set_attribute('agent.reason', budget.reason)
                if outcome != 'completed':
                    root.set_status(Status(StatusCode.ERROR))
                if delivery:
                    delivery.set_attribute('response.text_fragments', fragments)
                    delivery.set_attribute('response.state', outcome)
                    if ttft is not None:
                        delivery.set_attribute('response.ttft_ms', ttft)
                    delivery.end()
