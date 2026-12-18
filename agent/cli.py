import argparse
import json
import os
from urllib.parse import quote
from uuid import uuid4

import httpx

from agent.embeddings import CONFIG


def chat(client, dialog, text):
    with client.stream('POST', f'/dialogs/{dialog}/messages', headers={'Idempotency-Key': uuid4().hex}, json={'text': text}) as response:
        response.raise_for_status()
        name = None
        proposal = None
        for line in response.iter_lines():
            if line.startswith('event: '):
                name = line[7:]
            elif line.startswith('data: '):
                data = json.loads(line[6:])
                if name == 'text':
                    print(data['text'], end='', flush=True)
                elif name == 'done':
                    proposal = data.get('proposal')
                    print()
                    if proposal:
                        print('Предложение:', json.dumps(proposal, ensure_ascii=False))
                        print('Для создания: /confirm')
                elif name == 'error':
                    print('\nОшибка:', data['error'])
        return proposal


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--user', default='alice')
    parser.add_argument('--dialog', default=uuid4().hex)
    parser.add_argument('--url', default='http://127.0.0.1:8000')
    args = parser.parse_args()
    tokens = json.loads(os.environ.get('NIMBUSDESK_TOKENS') or '{}')
    if args.user not in tokens:
        raise SystemExit('Token for this user is not configured')
    dialog, proposal = args.dialog, None
    print('Диалог:', dialog)
    print('/remember ключ текст, /forget ключ, /confirm [идентификатор], /new [диалог], /exit')
    with httpx.Client(base_url=args.url, headers={'Authorization': f'Bearer {tokens[args.user]}'}, timeout=CONFIG['agent']['request_timeout_seconds'] + 10) as client:
        while True:
            try:
                text = input('> ').strip()
                if not text:
                    continue
                command, _, rest = text.partition(' ')
                if command == '/exit':
                    break
                if command == '/new':
                    dialog, proposal = rest or uuid4().hex, None
                    print('Диалог:', dialog)
                elif command == '/remember':
                    key, _, value = rest.partition(' ')
                    response = client.put('/memory/' + quote(key, safe=''), json={'value': value})
                    response.raise_for_status()
                    print(json.dumps(response.json(), ensure_ascii=False))
                elif command == '/forget':
                    response = client.delete('/memory/' + quote(rest, safe=''))
                    response.raise_for_status()
                    print(json.dumps(response.json(), ensure_ascii=False))
                elif command == '/confirm':
                    identifier = rest or (proposal['proposal_id'] if proposal else '')
                    if not identifier:
                        print('Нет предложения для подтверждения')
                        continue
                    response = client.post(f'/dialogs/{dialog}/proposals/{identifier}/confirm', headers={'Idempotency-Key': f'confirm-{identifier}'})
                    response.raise_for_status()
                    print(json.dumps(response.json(), ensure_ascii=False))
                    proposal = None
                else:
                    result = chat(client, dialog, text)
                    if result:
                        proposal = result
            except (EOFError, KeyboardInterrupt):
                print()
                break
            except httpx.HTTPStatusError as error:
                print('HTTP', error.response.status_code, error.response.text)
            except httpx.RequestError as error:
                print(type(error).__name__)


if __name__ == '__main__':
    main()
