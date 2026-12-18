import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic

from agent.embeddings import CONFIG
from tools.experiment import case_services, chat, db_metrics, experiment_template, manifest, percentiles, require_model, temporary_database, write_json


MIX = [
    ('alice', 'Сколько дней хранится корзина на Team?'),
    ('boris', 'Какой действующий тариф у нашей организации?'),
    ('alice', 'Разрешён ли файл 1200 МиБ по нашему текущему тарифу?'),
]


def run_load(output, concurrency):
    require_model()
    output.mkdir(parents=True, exist_ok=True)
    with experiment_template() as (admin, template, index_version):
        with temporary_database(admin, template) as (_, url):
            with case_services(url) as (agent, tokens, _):
                def request(index, phase):
                    user, text = MIX[index % len(MIX)]
                    dialog = f'load-{phase}-{index}'
                    result = chat(agent.url, tokens, user, dialog, text, dialog)
                    result['metrics'] = db_metrics(url, result.get('request_id'))
                    return {'phase': phase, 'index': index, 'user_id': user, 'query': text, **result}

                with ThreadPoolExecutor(max_workers=concurrency) as executor:
                    warmup = list(executor.map(lambda index: request(index, 'warmup'), range(len(MIX))))
                    write_json(output / 'warmup.json', warmup)
                    started = monotonic()
                    with (output / 'requests.jsonl').open('w', encoding='utf-8') as file:
                        results = []
                        for result in executor.map(lambda index: request(index, 'measured'), range(30)):
                            results.append(result)
                            file.write(json.dumps(result, ensure_ascii=False) + '\n')
                            file.flush()
                    elapsed = monotonic() - started

    success = [item for item in results if item['state'] == 'completed' and item['status_code'] == 200 and item['text'].strip()]
    metrics = [item['metrics'] for item in results if item['metrics']]
    upstream_429 = sum(attempt.get('http_status') == 429 for item in metrics for attempt in item['llm_attempts'])
    summary = {
        'config': CONFIG['agent']['version'], 'index_version': index_version, 'concurrency': concurrency, 'mix': MIX,
        'manifest': manifest(index_version), 'warmup_requests': len(warmup), 'requests': len(results), 'success': len(success),
        'errors': len(results) - len(success), 'http_429': sum(item['status_code'] == 429 for item in results),
        'upstream_429': upstream_429, 'wall_seconds': elapsed, 'requests_per_second': len(results) / elapsed,
        'client_ttft_ms': percentiles([item['ttft_ms'] for item in results if item['ttft_ms'] is not None]),
        'client_duration_ms': percentiles([item['duration_ms'] for item in results]),
        'server_ttft_ms': percentiles([item['ttft_ms'] for item in metrics if item['ttft_ms'] is not None]),
        'server_duration_ms': percentiles([item['duration_ms'] for item in metrics]),
        'llm_calls': sum(item['llm_calls'] for item in metrics), 'retries': sum(item['retries'] for item in metrics),
        'input_tokens': sum(item['input_tokens'] for item in metrics), 'output_tokens': sum(item['output_tokens'] for item in metrics),
        'cost': sum(item['cost'] for item in metrics) if metrics and all(item['cost'] is not None for item in metrics) else None,
    }
    write_json(output / 'summary.json', summary)
    print(json.dumps({key: value for key, value in summary.items() if key != 'manifest'}, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    parser.add_argument('--concurrency', type=int, choices=[1, 4, 8], required=True)
    args = parser.parse_args()
    run_load(args.output, args.concurrency)


if __name__ == '__main__':
    main()
