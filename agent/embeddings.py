import os
import tomllib
from functools import lru_cache
from pathlib import Path

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer


ROOT = Path(__file__).resolve().parents[1]
CONFIG = tomllib.loads((ROOT / 'config.toml').read_text(encoding='utf-8'))
VARIANT = os.environ.get('AGENT_CONFIG', 'baseline')
CONFIG['agent']['version'] = VARIANT
CONFIG['search']['lexical_weight'] = CONFIG['variants'][VARIANT]['lexical_weight']
CONFIG['llm_profile'] = os.environ.get('LLM_PROFILE', 'api')
if CONFIG['llm_profile'] == 'local':
    CONFIG['agent'].update(CONFIG['profiles']['local'])
    CONFIG['pricing']['enabled'] = False
EMBEDDING = CONFIG['embedding']
MODEL_DIR = ROOT / 'models'


def download_model():
    for filename in (EMBEDDING['model_file'], EMBEDDING['tokenizer_file']):
        hf_hub_download(
            repo_id=EMBEDDING['model'],
            revision=EMBEDDING['revision'],
            filename=filename,
            local_dir=MODEL_DIR,
        )


@lru_cache(maxsize=1)
def tokenizer():
    return Tokenizer.from_file(str(MODEL_DIR / EMBEDDING['tokenizer_file']))


@lru_cache(maxsize=1)
def model():
    options = ort.SessionOptions()
    options.intra_op_num_threads = EMBEDDING['threads']
    return ort.InferenceSession(
        str(MODEL_DIR / EMBEDDING['model_file']),
        sess_options=options,
        providers=['CPUExecutionProvider'],
    )


def embed(texts, prefix):
    result = []
    batch_size = EMBEDDING['batch_size']
    limit = EMBEDDING['max_tokens']
    pad_id = tokenizer().token_to_id('<pad>')

    for start in range(0, len(texts), batch_size):
        encoded = tokenizer().encode_batch([f'{prefix}: {text}' for text in texts[start:start + batch_size]])
        length = min(limit, max(len(item.ids) for item in encoded))
        ids = np.full((len(encoded), length), pad_id, dtype=np.int64)
        mask = np.zeros_like(ids)

        for i, item in enumerate(encoded):
            size = min(length, len(item.ids))
            ids[i, :size] = item.ids[:size]
            mask[i, :size] = 1

        arrays = {'input_ids': ids, 'attention_mask': mask, 'token_type_ids': np.zeros_like(ids)}
        inputs = {item.name: arrays[item.name] for item in model().get_inputs()}
        hidden = model().run(None, inputs)[0]
        pooled = (hidden * mask[..., None]).sum(axis=1) / mask.sum(axis=1, keepdims=True)
        normalized = pooled / np.linalg.norm(pooled, axis=1, keepdims=True)
        result.extend(normalized.tolist())

    return result


if __name__ == '__main__':
    download_model()
