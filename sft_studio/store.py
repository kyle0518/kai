"""Thread-safe local SQLite storage for resumable generation, cache and review."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import threading
import uuid

from .budget import BudgetExceeded, OPENAI_QUOTA_LIMITS, openai_quota_group, validate_usage
from .guards import SecretDetected, assert_no_secrets, content_errors, find_configured_secret


def now():
    return datetime.now(timezone.utc).isoformat()


def _session(row):
    if row is None:
        return None
    result = dict(row)
    result['messages'] = json.loads(result.pop('messages_json'))
    result['metadata'] = json.loads(result.pop('metadata_json'))
    return result


def _usage_values(usage):
    return validate_usage(usage)


class Store:
    def __init__(self, path, *, read_only=False):
        self.path = Path(path) if str(path) == ':memory:' else Path(path).expanduser().resolve()
        self.lock = threading.RLock()
        self.secrets = {}
        self._key_locks_guard = threading.Lock()
        self._key_locks = {}
        self.read_only = read_only
        if read_only:
            self.connection = sqlite3.connect(self.path.as_uri() + '?mode=ro', uri=True, timeout=30)
            self.connection.row_factory = sqlite3.Row
            self.connection.execute('BEGIN')
            return
        if str(path) != ':memory:':
            self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.connection = sqlite3.connect(
            str(path), timeout=30, check_same_thread=False,
        )
        if str(path) != ':memory:':
            self.path.chmod(0o600)
        self.connection.row_factory = sqlite3.Row
        # Serialize the first WAL transition as well as schema upgrades. Concurrent
        # PRAGMA journal_mode changes can fail immediately despite busy_timeout.
        with self.lock, self._interprocess_lock('sft-studio-schema', namespace='schema'):
            self.connection.execute('PRAGMA foreign_keys=ON')
            self.connection.execute('PRAGMA journal_mode=WAL')
            self.connection.execute('PRAGMA synchronous=FULL')
            self.connection.executescript("""
                CREATE TABLE IF NOT EXISTS cache (
                    key TEXT PRIMARY KEY,
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    request_json TEXT NOT NULL,
                    response_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS runs (
                    id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    finished_at TEXT,
                    status TEXT NOT NULL CHECK(status IN ('running','completed','failed','interrupted')),
                    pipeline_version INTEGER NOT NULL,
                    prompt_version INTEGER NOT NULL,
                    config_fingerprint TEXT NOT NULL,
                    config_json TEXT NOT NULL,
                    character_json TEXT NOT NULL,
                    scenarios_json TEXT NOT NULL,
                    selection_json TEXT NOT NULL,
                    plan_json TEXT NOT NULL,
                    code_sha256_json TEXT NOT NULL,
                    summary_json TEXT NOT NULL DEFAULT '{}'
                );
                CREATE INDEX IF NOT EXISTS runs_created ON runs(created_at, id);
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY,
                    run_key TEXT NOT NULL UNIQUE,
                    root_run_key TEXT NOT NULL DEFAULT '',
                    content_hash TEXT NOT NULL,
                    scenario_id TEXT NOT NULL,
                    family_id TEXT NOT NULL,
                    status TEXT NOT NULL CHECK(status IN ('pending','approved','rejected','failed')),
                    messages_json TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    review_note TEXT NOT NULL DEFAULT '',
                    reviewer TEXT NOT NULL DEFAULT '',
                    run_id TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    reviewed_at TEXT
                );
                CREATE INDEX IF NOT EXISTS sessions_status ON sessions(status, created_at);
                CREATE INDEX IF NOT EXISTS sessions_content ON sessions(content_hash);
                CREATE TABLE IF NOT EXISTS calls (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    turn INTEGER NOT NULL,
                    role TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    cache_key TEXT NOT NULL,
                    cached INTEGER NOT NULL,
                    run_id TEXT NOT NULL DEFAULT '',
                    prompt_tokens INTEGER NOT NULL,
                    completion_tokens INTEGER NOT NULL,
                    total_tokens INTEGER NOT NULL,
                    reasoning_text TEXT NOT NULL DEFAULT '',
                    reasoning_tokens INTEGER,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS calls_session ON calls(session_id);
                CREATE INDEX IF NOT EXISTS calls_quota
                    ON calls(provider, cached, created_at, model);
                CREATE TABLE IF NOT EXISTS quota_reservations (
                    id TEXT PRIMARY KEY,
                    quota_group TEXT NOT NULL,
                    amount INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS quota_reservations_group
                    ON quota_reservations(quota_group, created_at);
                CREATE TABLE IF NOT EXISTS quota_resets (
                    quota_group TEXT PRIMARY KEY,
                    reset_at TEXT NOT NULL
                );
            """)
            session_columns = {row['name'] for row in self.connection.execute('PRAGMA table_info(sessions)')}
            if 'reviewer' not in session_columns:
                self.connection.execute(
                    "ALTER TABLE sessions ADD COLUMN reviewer TEXT NOT NULL DEFAULT ''")
            if 'run_id' not in session_columns:
                self.connection.execute(
                    "ALTER TABLE sessions ADD COLUMN run_id TEXT NOT NULL DEFAULT ''")
            if 'root_run_key' not in session_columns:
                self.connection.execute(
                    "ALTER TABLE sessions ADD COLUMN root_run_key TEXT NOT NULL DEFAULT ''")
                self.connection.execute(
                    "UPDATE sessions SET root_run_key=run_key WHERE root_run_key=''")
            call_columns = {row['name'] for row in self.connection.execute('PRAGMA table_info(calls)')}
            if 'run_id' not in call_columns:
                self.connection.execute(
                    "ALTER TABLE calls ADD COLUMN run_id TEXT NOT NULL DEFAULT ''")
            if 'reasoning_text' not in call_columns:
                self.connection.execute(
                    "ALTER TABLE calls ADD COLUMN reasoning_text TEXT NOT NULL DEFAULT ''")
            if 'reasoning_tokens' not in call_columns:
                self.connection.execute('ALTER TABLE calls ADD COLUMN reasoning_tokens INTEGER')
            self.connection.execute(
                'CREATE INDEX IF NOT EXISTS sessions_run ON sessions(run_id, created_at)')
            self.connection.execute('CREATE INDEX IF NOT EXISTS calls_run ON calls(run_id)')
            self.connection.execute(
                'CREATE INDEX IF NOT EXISTS sessions_root ON sessions(root_run_key, created_at, id)')
            self.connection.commit()

    def set_secrets(self, secrets):
        """Set in-memory values used only for exact content guards, never persisted."""
        self.secrets = dict(secrets or {})

    def _check(self, value, label):
        if self.secrets:
            assert_no_secrets(value, self.secrets, label)

    @contextmanager
    def _interprocess_lock(self, key, *, namespace='cache'):
        if str(self.path) == ':memory:':
            yield
            return
        stripe = hashlib.sha256(key.encode()).digest()[0] % 64
        directory = self.path.parent / 'locks' / namespace
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        path = directory / f'{stripe:02d}.lock'
        flags = os.O_RDWR | os.O_CREAT | getattr(os, 'O_NOFOLLOW', 0)
        descriptor = os.open(path, flags, 0o600)
        with os.fdopen(descriptor, 'r+') as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)

    @contextmanager
    def _key_lock(self, key, namespace):
        """Thread and interprocess singleflight with bounded lock files."""
        with self._key_locks_guard:
            entry = self._key_locks.get(key)
            if entry is None:
                entry = [threading.Lock(), 0]
                self._key_locks[key] = entry
            entry[1] += 1
            lock = entry[0]
        lock.acquire()
        try:
            if str(self.path) == ':memory:':
                yield
            else:
                with self._interprocess_lock(key, namespace=namespace):
                    yield
        finally:
            lock.release()
            with self._key_locks_guard:
                entry[1] -= 1
                if entry[1] == 0 and self._key_locks.get(key) is entry:
                    del self._key_locks[key]

    @contextmanager
    def cache_lock(self, key):
        with self._key_lock('cache:' + key, 'cache'):
            yield

    @contextmanager
    def generation_lock(self, root_run_key):
        """Serialize the full check/generate/save lifecycle for one scenario root."""
        with self._key_lock('generation:' + root_run_key, 'generation'):
            yield

    def close(self):
        with self.lock:
            self.connection.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def create_run(self, *, config, character, scenarios, selection, plan,
                   pipeline_version, prompt_version, config_fingerprint, code_sha256):
        run_id = uuid.uuid4().hex
        payload = {
            'config': config, 'character': character, 'scenarios': scenarios,
            'selection': selection, 'plan': plan, 'code_sha256': code_sha256,
        }
        self._check(payload, 'run write')
        with self.lock:
            self.connection.execute(
                'INSERT INTO runs(id,created_at,status,pipeline_version,prompt_version,'
                'config_fingerprint,config_json,character_json,scenarios_json,selection_json,'
                'plan_json,code_sha256_json,summary_json) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)',
                (run_id, now(), 'running', int(pipeline_version), int(prompt_version),
                 config_fingerprint, json.dumps(config, ensure_ascii=False, sort_keys=True),
                 json.dumps(character, ensure_ascii=False, sort_keys=True),
                 json.dumps(scenarios, ensure_ascii=False, sort_keys=True),
                 json.dumps(selection, ensure_ascii=False, sort_keys=True),
                 json.dumps(plan, ensure_ascii=False, sort_keys=True),
                 json.dumps(code_sha256, ensure_ascii=False, sort_keys=True), '{}'),
            )
            self.connection.commit()
        return run_id

    def finish_run(self, run_id, status, summary=None):
        if status not in ('completed', 'failed', 'interrupted'):
            raise ValueError('Run finish status must be completed, failed, or interrupted')
        summary = dict(summary or {})
        self._check({'run_id': run_id, 'summary': summary}, 'run summary')
        with self.lock:
            cursor = self.connection.execute(
                'UPDATE runs SET status=?,finished_at=?,summary_json=? WHERE id=?',
                (status, now(), json.dumps(summary, ensure_ascii=False, sort_keys=True), run_id),
            )
            self.connection.commit()
            if cursor.rowcount != 1:
                raise ValueError(f'Unknown run: {run_id}')
        return self.get_run(run_id)

    @staticmethod
    def _run(row):
        if row is None:
            return None
        result = dict(row)
        for key in ('config_json', 'character_json', 'scenarios_json', 'selection_json',
                    'plan_json', 'code_sha256_json', 'summary_json'):
            result[key.removesuffix('_json')] = json.loads(result.pop(key))
        return result

    def get_run(self, run_id):
        with self.lock:
            row = self.connection.execute('SELECT * FROM runs WHERE id=?', (run_id,)).fetchone()
            result = self._run(row)
            if result is not None:
                self._check(result, 'run audit')
            return result

    def list_runs(self, *, limit=20):
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
            raise ValueError('run limit must be a non-negative integer')
        with self.lock:
            rows = self.connection.execute(
                'SELECT * FROM runs ORDER BY created_at DESC, id DESC LIMIT ?', (limit,)).fetchall()
            result = [self._run(row) for row in rows]
            for run in result:
                self._check(run, 'run audit')
            return result

    def get_cache(self, key):
        with self.lock:
            row = self.connection.execute('SELECT * FROM cache WHERE key=?', (key,)).fetchone()
            if row is None:
                return None
            result = {
                'provider': row['provider'], 'model': row['model'],
                'request': json.loads(row['request_json']),
                'response': json.loads(row['response_json']),
                'created_at': row['created_at'],
            }
            try:
                self._check(result, 'cached request/response')
            except SecretDetected:
                self.connection.execute('DELETE FROM cache WHERE key=?', (key,))
                self.connection.commit()
                raise
            return result

    def put_cache(self, key, provider, model, request, response):
        self._check({'provider': provider, 'model': model, 'request': request, 'response': response},
                    'cache write')
        with self.lock:
            self.connection.execute(
                'INSERT OR IGNORE INTO cache(key,provider,model,request_json,response_json,created_at) '
                'VALUES(?,?,?,?,?,?)',
                (key, provider, model,
                 json.dumps(request, ensure_ascii=False, sort_keys=True),
                 json.dumps(response, ensure_ascii=False, sort_keys=True), now()),
            )
            self.connection.commit()

    def replace_cache_response(self, key, response):
        """Migrate a legacy cached response through the current privacy sanitizer."""
        self._check({'response': response}, 'cache migration')
        with self.lock:
            self.connection.execute(
                'UPDATE cache SET response_json=? WHERE key=?',
                (json.dumps(response, ensure_ascii=False, sort_keys=True), key),
            )
            self.connection.commit()

    def delete_cache(self, key):
        """Invalidate rejected content so a retry cannot replay the same bad answer."""
        with self.lock:
            self.connection.execute('DELETE FROM cache WHERE key=?', (key,))
            self.connection.commit()

    def record_call(self, *, session_id, turn, role, provider, model, cache_key,
                    cached, usage, reasoning_text='', reasoning_tokens=None, run_id=''):
        values = _usage_values(usage)
        if not isinstance(reasoning_text, str):
            raise ValueError('reasoning_text must be text')
        reasoning_text = reasoning_text.strip()
        if reasoning_tokens is not None:
            if isinstance(reasoning_tokens, bool) or not isinstance(reasoning_tokens, int) \
                    or reasoning_tokens < 0:
                raise ValueError('reasoning_tokens must be a non-negative integer')
        # Usage must still be recorded if a response contains a configured credential.
        if find_configured_secret(reasoning_text, self.secrets):
            reasoning_text = ''
        self._check({'session_id': session_id, 'role': role, 'provider': provider,
                     'model': model, 'run_id': run_id}, 'call metadata')
        with self._interprocess_lock('openai-quota', namespace='quota'):
            with self.lock:
                self.connection.execute(
                    'INSERT INTO calls(session_id,turn,role,provider,model,cache_key,cached,run_id,'
                    'prompt_tokens,completion_tokens,total_tokens,reasoning_text,reasoning_tokens,'
                    'created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                    (session_id, turn, role, provider, model, cache_key, int(cached), run_id,
                     values['prompt_tokens'], values['completion_tokens'], values['total_tokens'],
                     reasoning_text, reasoning_tokens, now()),
                )
                self.connection.commit()

    def list_calls(self, session_id=None, *, limit=None):
        sql = (
            'SELECT id,session_id,turn,role,provider,model,cache_key,cached,run_id,'
            'prompt_tokens,completion_tokens,total_tokens,reasoning_text,reasoning_tokens,created_at '
            'FROM calls'
        )
        params = ()
        if session_id is not None:
            sql += ' WHERE session_id=?'
            params = (session_id,)
        sql += ' ORDER BY id ASC'
        if limit is not None:
            if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
                raise ValueError('call limit must be a non-negative integer')
            sql += ' LIMIT ?'
            params = (*params, limit)
        with self.lock:
            rows = self.connection.execute(sql, params).fetchall()
            result = [dict(row) for row in rows]
            for call in result:
                self._check(call, 'call audit')
            return result

    def _quota_reset_at(self, group):
        row = self.connection.execute(
            'SELECT reset_at FROM quota_resets WHERE quota_group=?', (group,)).fetchone()
        return row['reset_at'] if row is not None else None

    def _quota_used(self, group, reset_at):
        if group not in OPENAI_QUOTA_LIMITS:
            raise ValueError(f'Unknown OpenAI quota group: {group}')
        sql = (
            "SELECT model,COALESCE(SUM(total_tokens),0) AS tokens FROM calls "
            "WHERE provider='openai' AND cached=0"
        )
        params = []
        if reset_at is not None:
            sql += ' AND created_at > ?'
            params.append(reset_at)
        sql += ' GROUP BY model'
        rows = self.connection.execute(sql, params).fetchall()
        return sum(int(row['tokens']) for row in rows
                   if openai_quota_group(row['model']) == group)

    def _quota_reserved(self, group):
        return int(self.connection.execute(
            'SELECT COALESCE(SUM(amount),0) FROM quota_reservations WHERE quota_group=?',
            (group,)).fetchone()[0])

    def _quota_group_status(self, group, limit):
        reset_at = self._quota_reset_at(group)
        used = self._quota_used(group, reset_at)
        reserved = self._quota_reserved(group)
        return {
            'group': group, 'limit': limit, 'used': used, 'reserved': reserved,
            'remaining': max(0, limit - used - reserved),
            'overrun': max(0, used - limit),
            'exhausted': used + reserved >= limit,
            'reset_at': reset_at,
        }

    def quota_status(self, limits):
        if set(limits) != set(OPENAI_QUOTA_LIMITS):
            raise ValueError('OpenAI quota limits must define astra_sol and terra_luna')
        if self.read_only:
            return {group: self._quota_group_status(group, limit) for group, limit in limits.items()}
        with self._interprocess_lock('openai-quota', namespace='quota'):
            with self.lock:
                return {group: self._quota_group_status(group, limits[group])
                        for group in OPENAI_QUOTA_LIMITS}

    def reserve_quota(self, group, amount, limit):
        if group not in OPENAI_QUOTA_LIMITS:
            raise ValueError(f'Unknown OpenAI quota group: {group}')
        amount = int(amount)
        if amount < 0:
            raise ValueError('quota reservation cannot be negative')
        with self._interprocess_lock('openai-quota', namespace='quota'):
            with self.lock:
                status = self._quota_group_status(group, limit)
                if status['used'] + status['reserved'] + amount > limit:
                    raise BudgetExceeded(status, amount)
                reservation_id = uuid.uuid4().hex
                self.connection.execute(
                    'INSERT INTO quota_reservations(id,quota_group,amount,created_at) VALUES(?,?,?,?)',
                    (reservation_id, group, amount, now()),
                )
                self.connection.commit()
                return reservation_id

    def settle_quota(self, reservation_id):
        if reservation_id is None:
            return
        with self._interprocess_lock('openai-quota', namespace='quota'):
            with self.lock:
                self.connection.execute('DELETE FROM quota_reservations WHERE id=?', (reservation_id,))
                self.connection.commit()

    def reset_quotas(self, groups, *, force=False):
        groups = tuple(groups)
        if groups == ('all',):
            groups = tuple(OPENAI_QUOTA_LIMITS)
        if not groups or any(group not in OPENAI_QUOTA_LIMITS for group in groups):
            raise ValueError('Quota reset requires astra_sol, terra_luna, or all')
        with self._interprocess_lock('openai-quota', namespace='quota'):
            with self.lock:
                active = []
                for group in groups:
                    count = self.connection.execute(
                        'SELECT COUNT(*) FROM quota_reservations WHERE quota_group=?', (group,)).fetchone()[0]
                    if count:
                        active.append(f'{group}={count}')
                if active and not force:
                    raise ValueError(
                        'Cannot reset quota while reservations are active: ' + ', '.join(active)
                        + '; wait for generation to finish or use --force.')
                reset_at = now()
                for group in groups:
                    self.connection.execute(
                        'INSERT OR REPLACE INTO quota_resets(quota_group,reset_at) VALUES(?,?)',
                        (group, reset_at),
                    )
                    if force:
                        self.connection.execute(
                            'DELETE FROM quota_reservations WHERE quota_group=?', (group,))
                self.connection.commit()

    def get_by_run_key(self, run_key):
        with self.lock:
            row = self.connection.execute('SELECT * FROM sessions WHERE run_key=?', (run_key,)).fetchone()
            result = _session(row)
            if result is not None:
                self._check(result, 'stored session')
            return result

    def get_latest_by_root_run_key(self, root_run_key):
        with self.lock:
            row = self.connection.execute(
                'SELECT * FROM sessions WHERE root_run_key=? ORDER BY created_at DESC, id DESC LIMIT 1',
                (root_run_key,),
            ).fetchone()
            result = _session(row)
            if result is not None:
                self._check(result, 'stored session')
            return result

    def get_session(self, session_id):
        with self.lock:
            row = self.connection.execute('SELECT * FROM sessions WHERE id=?', (session_id,)).fetchone()
            result = _session(row)
            if result is not None:
                self._check(result, 'stored session')
            return result

    def save_session(self, session):
        self._check(session, 'session write')
        values = (
            session['id'], session['run_key'], session.get('root_run_key') or session['run_key'],
            session['content_hash'], session['scenario_id'],
            session['family_id'], session['status'],
            json.dumps(session['messages'], ensure_ascii=False),
            json.dumps(session['metadata'], ensure_ascii=False, sort_keys=True),
            session.get('review_note', ''), session.get('reviewer', ''), session.get('run_id', ''),
            session.get('created_at') or now(), session.get('reviewed_at'),
        )
        with self.lock:
            cursor = self.connection.execute(
                'INSERT OR IGNORE INTO sessions(id,run_key,root_run_key,content_hash,scenario_id,family_id,status,'
                'messages_json,metadata_json,review_note,reviewer,run_id,created_at,reviewed_at) '
                'VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)', values,
            )
            self.connection.commit()
            created = cursor.rowcount == 1
        return created, self.get_session(session['id']) if created else self.get_by_run_key(session['run_key'])

    def list_sessions(self, status=None, *, limit=None, offset=0, after=None, run_id=None):
        sql = 'SELECT * FROM sessions'
        params = ()
        conditions = []
        if status is not None:
            conditions.append('status=?')
            params = (status,)
        if run_id is not None:
            conditions.append('run_id=?')
            params = (*params, run_id)
        if after is not None:
            if not isinstance(after, (tuple, list)) or len(after) != 2 \
                    or not all(isinstance(item, str) for item in after):
                raise ValueError('session cursor must be a (created_at, id) pair')
            conditions.append('(created_at > ? OR (created_at = ? AND id > ?))')
            params = (*params, after[0], after[0], after[1])
        if conditions:
            sql += ' WHERE ' + ' AND '.join(conditions)
        sql += ' ORDER BY created_at ASC, id ASC'
        if limit is not None:
            if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
                raise ValueError('session limit must be a non-negative integer')
            sql += ' LIMIT ?'
            params = (*params, limit)
        if offset:
            if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
                raise ValueError('session offset must be a non-negative integer')
            if limit is None:
                sql += ' LIMIT -1'
            sql += ' OFFSET ?'
            params = (*params, offset)
        with self.lock:
            rows = self.connection.execute(sql, params).fetchall()
            result = [_session(row) for row in rows]
            for session in result:
                self._check(session, 'session review/export')
            return result

    def set_review(self, session_id, decision, note='', *, reviewer='local', expected_status=None,
                   expected_content_hash=None):
        if decision not in ('approved', 'rejected'):
            raise ValueError('Review decision must be approved or rejected')
        expected_status = expected_status or 'pending'
        if expected_status not in ('pending', 'rejected', 'approved'):
            raise ValueError('Invalid expected review status')
        if not isinstance(note, str) or len(note) > 4000 or (note and content_errors(note)):
            raise ValueError('Review note must be bounded text without private/control content')
        reviewer = str(reviewer or '').strip() or 'local'
        if len(reviewer) > 200 or content_errors(reviewer):
            raise ValueError('Reviewer must be bounded text without private/control content')
        if expected_content_hash is not None and not isinstance(expected_content_hash, str):
            raise ValueError('Expected content hash must be text')
        self._check({'note': note, 'reviewer': reviewer}, 'review metadata')
        with self.lock:
            sql = ('UPDATE sessions SET status=?,review_note=?,reviewer=?,reviewed_at=? '
                   'WHERE id=? AND status=?')
            params = [decision, note, reviewer, now(), session_id, expected_status]
            if expected_content_hash is not None:
                sql += ' AND content_hash=?'
                params.append(expected_content_hash)
            cursor = self.connection.execute(sql, params)
            self.connection.commit()
            if cursor.rowcount != 1:
                row = self.connection.execute(
                    'SELECT status,content_hash FROM sessions WHERE id=?', (session_id,)).fetchone()
                if row is None:
                    raise ValueError(f'Unknown session: {session_id}')
                if expected_content_hash is not None and row['content_hash'] != expected_content_hash:
                    raise ValueError(f'Session {session_id} content changed; reload before reviewing')
                raise ValueError(
                    f'Session {session_id} status changed from {expected_status} to {row["status"]}; '
                    'reload before reviewing')
        return self.get_session(session_id)

    def run_usage(self, run_id):
        """Count retries and rejected work, excluding local cache replays."""
        with self.lock:
            rows = self.connection.execute(
                """SELECT role, provider, model, COUNT(*) AS requests,
                          SUM(prompt_tokens) AS input_tokens, SUM(completion_tokens) AS output_tokens,
                          SUM(CASE WHEN total_tokens != prompt_tokens + completion_tokens
                                   OR total_tokens <= 0 THEN 1 ELSE 0 END) AS unknown_usage
                   FROM calls WHERE run_id=? AND cached=0
                   GROUP BY role, provider, model ORDER BY role, provider, model""", (run_id,))
            return [dict(row) for row in rows]

    def stats(self, *, run_id=None):
        if run_id is not None and (not isinstance(run_id, str) or not run_id):
            raise ValueError('run_id must be non-empty text')
        session_where = ' WHERE run_id=?' if run_id is not None else ''
        call_where = ' WHERE run_id=?' if run_id is not None else ''
        params = (run_id,) if run_id is not None else ()
        with self.lock:
            counts = {name: 0 for name in ('pending', 'approved', 'rejected', 'failed')}
            counts.update({row['status']: row['n'] for row in self.connection.execute(
                'SELECT status,COUNT(*) AS n FROM sessions' + session_where + ' GROUP BY status', params)})
            run_counts = {name: 0 for name in ('running', 'completed', 'failed', 'interrupted')}
            if run_id is None:
                run_counts.update({row['status']: row['n'] for row in self.connection.execute(
                    'SELECT status,COUNT(*) AS n FROM runs GROUP BY status')})
            else:
                row = self.connection.execute('SELECT status FROM runs WHERE id=?', (run_id,)).fetchone()
                if row is not None:
                    run_counts[row['status']] = 1
            cache_entries = self.connection.execute('SELECT COUNT(*) FROM cache').fetchone()[0]
            calls, cached, tokens, billable, cached_tokens = self.connection.execute(
                'SELECT COUNT(*),COALESCE(SUM(cached),0),COALESCE(SUM(total_tokens),0),'
                'COALESCE(SUM(CASE WHEN cached=0 THEN total_tokens ELSE 0 END),0),'
                'COALESCE(SUM(CASE WHEN cached=1 THEN total_tokens ELSE 0 END),0) FROM calls'
                + call_where, params,
            ).fetchone()
            reasoning_records, reasoning_text_records, reasoning_tokens, cached_reasoning_tokens = (
                self.connection.execute(
                    'SELECT COUNT(*),COALESCE(SUM(CASE WHEN reasoning_text != \'\' THEN 1 ELSE 0 END),0),'
                    'COALESCE(SUM(CASE WHEN cached=0 THEN reasoning_tokens ELSE 0 END),0),'
                    'COALESCE(SUM(CASE WHEN cached=1 THEN reasoning_tokens ELSE 0 END),0) '
                    "FROM calls WHERE reasoning_text != '' OR reasoning_tokens IS NOT NULL"
                    + (' AND run_id=?' if run_id is not None else ''), params,
                ).fetchone()
            )
        return {
            'sessions': counts, 'runs': run_counts, 'cache_entries': cache_entries,
            'calls': calls, 'cached_calls': cached, 'total_tokens': tokens,
            'billable_tokens': billable, 'cached_tokens': cached_tokens,
            'reasoning_records': reasoning_records,
            'reasoning_text_records': reasoning_text_records,
            'reasoning_tokens': reasoning_tokens,
            'cached_reasoning_tokens': cached_reasoning_tokens,
        }
