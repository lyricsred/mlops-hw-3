import json
import os
from pathlib import Path

import psycopg


def seed(database_url):
    root = Path(__file__).resolve().parents[1]
    state = json.loads((root / 'data/service_state.json').read_text(encoding='utf-8'))

    with psycopg.connect(database_url) as conn:
        conn.execute((root / 'db/init.sql').read_text(encoding='utf-8'))

        with conn.cursor() as cursor:
            cursor.executemany('''
                INSERT INTO nimbusdesk.accounts
                    (tenant_id, name, plan, region, storage_used_gib, storage_limit_gib)
                VALUES
                    (%(tenant_id)s, %(name)s, %(plan)s, %(region)s, %(storage_used_gib)s, %(storage_limit_gib)s)
                ON CONFLICT (tenant_id) DO NOTHING
            ''', state['accounts'])

            cursor.executemany('''
                INSERT INTO nimbusdesk.identities (user_id, tenant_id, role)
                VALUES (%(user_id)s, %(tenant_id)s, %(role)s)
                ON CONFLICT (user_id) DO NOTHING
            ''', state['identities'])

            cursor.executemany('''
                INSERT INTO nimbusdesk.service_statuses
                    (service_id, region, status, incident_id, description)
                VALUES
                    (%(service_id)s, %(region)s, %(status)s, %(incident_id)s, %(description)s)
                ON CONFLICT (service_id, region) DO NOTHING
            ''', state['service_statuses'])

            cursor.executemany('''
                INSERT INTO nimbusdesk.tickets
                    (ticket_id, user_id, tenant_id, service_id, subject, description, priority, status)
                VALUES
                    (%(ticket_id)s, %(user_id)s, %(tenant_id)s, %(service_id)s,
                     %(subject)s, %(description)s, %(priority)s, %(status)s)
                ON CONFLICT (ticket_id) DO NOTHING
            ''', state['tickets'])


if __name__ == '__main__':
    seed(os.environ['DATABASE_URL'])
    print('NimbusDesk data seeded')
