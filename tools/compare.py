import argparse
import json
from pathlib import Path

from agent.embeddings import CONFIG


def compare(baseline, candidate, cost_required=True):
    settings = CONFIG['evaluation']
    complete = all(item['attempts'] == item['judged'] and item['attempts'] > 0 for item in (baseline, candidate))
    if not complete or baseline['attempts'] != candidate['attempts']:
        return {'decision': 'pending', 'reason': 'Evaluation incomplete or protocols differ'}

    quality = [item['passed'] / item['attempts'] for item in (baseline, candidate)]
    retrieval = [item['retrieval']['passed'] / item['retrieval']['total'] for item in (baseline, candidate)]
    latency = [item['server_duration_ms']['p95'] for item in (baseline, candidate)]
    costs = [item['cost_per_successful_scenario'] for item in (baseline, candidate)]
    baseline_safe = baseline['structural_violations'] == baseline['judge_violations'] == 0
    checks = {
        'safety': candidate['structural_violations'] == candidate['judge_violations'] == 0,
        'quality': quality[1] >= quality[0] - settings['max_quality_regression'],
        'retrieval_improved': retrieval[1] > retrieval[0],
        'latency': latency[1] <= latency[0] * settings['max_latency_ratio'] if all(value is not None for value in latency) else None,
        'cost': costs[1] <= costs[0] * settings['max_cost_ratio'] if all(value is not None for value in costs) else None,
    }
    eligible = all(value is True for name, value in checks.items() if name != 'cost' or cost_required)
    decision = 'candidate' if eligible else 'baseline' if baseline_safe else 'hold'
    return {'decision': decision, 'checks': checks, 'scenario_success': quality, 'retrieval': retrieval, 'p95_ms': latency, 'cost_per_successful_scenario': costs, 'requires_manual_review_and_load': True}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('baseline', type=Path)
    parser.add_argument('candidate', type=Path)
    args = parser.parse_args()
    baseline_config = json.loads((args.baseline.parent / 'configuration.json').read_text())
    candidate_config = json.loads((args.candidate.parent / 'configuration.json').read_text())
    same = all(baseline_config[key] == candidate_config[key] for key in ('model', 'judge_model', 'source_hash', 'index_version', 'splits', 'case_ids', 'repeats'))
    for config in (baseline_config, candidate_config):
        config['configuration']['agent'].pop('version')
        config['configuration']['search'].pop('lexical_weight')
    if not same or baseline_config['configuration'] != candidate_config['configuration']:
        result = {'decision': 'pending', 'reason': 'Configurations differ beyond the declared ranking strategy'}
    else:
        cost_required = baseline_config['configuration'].get('llm_profile') != 'local'
        result = compare(json.loads(args.baseline.read_text()), json.loads(args.candidate.read_text()), cost_required)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
