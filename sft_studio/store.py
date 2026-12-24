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

from .guards import SecretDetected, assert_no_secrets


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
    try:
        values = {key: int(usage.get(key, 0) or 0)
                  for key in ('prompt_tokens', 'completion_tokens', 'total_tokens')}
    except (TypeError, ValueError) as error:
        raise ValueError('invalid provider token usage') from error
    if any(value < 0 for value in values.values()):
        raise ValueError('provider token usage cannot be negative')
    if values['total_tokens'] < values['prompt_tokens'] + values['completion_tokens']:
        raise ValueError('provider total_tokens is smaller than prompt+completion')
    return values


class Store:
    def __init__(self, path):
        self.path = Path(path) if str(path) == ':memory:' else Path(path).expanduser().resolve()
        self.lock = threading.RLock()
        self.secrets = {}
        self._cache_locks_guard = threading.Lock()
        self._cache_locks = {}
        if str(path) != ':memory:':
            self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.connection = sqlite3.connect(
            str(path), timeout=30, check_same_thread=False,
        )
        if str(path) != ':memory:':
            self.path.chmod(0o600)
        self.connection.row_factory = sqlite3.Row
        with self.lock:
            self.connection.execute('PRAGMA foreign_keys=ON')
            self.connection.execute('PRAGMA journal_mode=WAL')
            self.connection.execute('PRAGMA synchronous=NORMAL')
            self.connection.executescript("""
                CREATE TABLE IF NOT EXISTS cache (
                    key TEXT PRIMARY KEY,
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    request_json TEXT NOT NULL,
                    response_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY,
                    run_key TEXT NOT NULL UNIQUE,
                    content_hash TEXT NOT NULL,
                    scenario_id TEXT NOT NULL,
                    family_id TEXT NOT NULL,
                    status TEXT NOT NULL CHECK(status IN ('pending','approved','rejected','failed')),
                    messages_json TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    review_note TEXT NOT NULL DEFAULT '',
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
                    prompt_tokens INTEGER NOT NULL,
                    completion_tokens INTEGER NOT NULL,
                    total_tokens INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS calls_session ON calls(session_id);
            """)
            self.connection.commit()

    def set_secrets(self, secrets):
        """Set in-memory values used only for exact content guards, never persisted."""
        self.secrets = dict(secrets or {})

    def _check(self, value, label):
        if self.secrets:
            assert_no_secrets(value, self.secrets, label)

    @contextmanager
    def _interprocess_lock(self, key):
        if str(self.path) == ':memory:':
            yield
            return
        stripe = hashlib.sha256(key.encode()).digest()[0] % 64
        directory = self.path.parent / 'locks'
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
    def cache_lock(self, key):
        """Thread and interprocess singleflight with bounded lock files."""
        with self._cache_locks_guard:
            entry = self._cache_locks.get(key)
            if entry is None:
                entry = [threading.Lock(), 0]
                self._cache_locks[key] = entry
            entry[1] += 1
            lock = entry[0]
        lock.acquire()
        try:
            with self._interprocess_lock(key):
                yield
        finally:
            lock.release()
            with self._cache_locks_guard:
                entry[1] -= 1
                if entry[1] == 0 and self._cache_locks.get(key) is entry:
                    del self._cache_locks[key]

    def close(self):
        with self.lock:
            self.connection.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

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

    def delete_cache(self, key):
        """Invalidate rejected content so a retry cannot replay the same bad answer."""
        with self.lock:
            self.connection.execute('DELETE FROM cache WHERE key=?', (key,))
            self.connection.commit()

    def record_call(self, *, session_id, turn, role, provider, model, cache_key,
                    cached, usage):
        values = _usage_values(usage)
        self._check({'session_id': session_id, 'role': role, 'provider': provider, 'model': model},
                    'call metadata')
        with self.lock:
            self.connection.execute(
                'INSERT INTO calls(session_id,turn,role,provider,model,cache_key,cached,'
                'prompt_tokens,completion_tokens,total_tokens,created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?)',
                (session_id, turn, role, provider, model, cache_key, int(cached),
                 values['prompt_tokens'], values['completion_tokens'], values['total_tokens'], now()),
            )
            self.connection.commit()

    def get_by_run_key(self, run_key):
        with self.lock:
            row = self.connection.execute('SELECT * FROM sessions WHERE run_key=?', (run_key,)).fetchone()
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
            session['id'], session['run_key'], session['content_hash'], session['scenario_id'],
            session['family_id'], session['status'],
            json.dumps(session['messages'], ensure_ascii=False),
            json.dumps(session['metadata'], ensure_ascii=False, sort_keys=True),
            session.get('review_note', ''), session.get('created_at') or now(), session.get('reviewed_at'),
        )
        with self.lock:
            cursor = self.connection.execute(
                'INSERT OR IGNORE INTO sessions(id,run_key,content_hash,scenario_id,family_id,status,'
                'messages_json,metadata_json,review_note,created_at,reviewed_at) '
                'VALUES(?,?,?,?,?,?,?,?,?,?,?)', values,
            )
            self.connection.commit()
            created = cursor.rowcount == 1
        return created, self.get_session(session['id']) if created else self.get_by_run_key(session['run_key'])

    def list_sessions(self, status=None, *, limit=None):
        sql = 'SELECT * FROM sessions'
        params = ()
        if status is not None:
            sql += ' WHERE status=?'
            params = (status,)
        sql += ' ORDER BY created_at ASC, id ASC'
        if limit is not None:
            sql += ' LIMIT ?'
            params = (*params, limit)
        with self.lock:
            rows = self.connection.execute(sql, params).fetchall()
            result = [_session(row) for row in rows]
            for session in result:
                self._check(session, 'session review/export')
            return result

    def set_review(self, session_id, decision, note='', *, reviewer='local'):
        if decision not in ('approved', 'rejected'):
            raise ValueError('Review decision must be approved or rejected')
        self._check({'note': note, 'reviewer': reviewer}, 'review metadata')
        with self.lock:
            cursor = self.connection.execute(
                'UPDATE sessions SET status=?,review_note=?,reviewed_at=? WHERE id=?',
                (decision, note, now(), session_id),
            )
            self.connection.commit()
            if cursor.rowcount != 1:
                raise ValueError(f'Unknown session: {session_id}')
        return self.get_session(session_id)

    def stats(self):
        with self.lock:
            counts = {name: 0 for name in ('pending', 'approved', 'rejected', 'failed')}
            counts.update({row['status']: row['n'] for row in self.connection.execute(
                'SELECT status,COUNT(*) AS n FROM sessions GROUP BY status')})
            cache_entries = self.connection.execute('SELECT COUNT(*) FROM cache').fetchone()[0]
            calls, cached, tokens, billable, cached_tokens = self.connection.execute(
                'SELECT COUNT(*),COALESCE(SUM(cached),0),COALESCE(SUM(total_tokens),0),'
                'COALESCE(SUM(CASE WHEN cached=0 THEN total_tokens ELSE 0 END),0),'
                'COALESCE(SUM(CASE WHEN cached=1 THEN total_tokens ELSE 0 END),0) FROM calls'
            ).fetchone()
        return {
            'sessions': counts, 'cache_entries': cache_entries,
            'calls': calls, 'cached_calls': cached, 'total_tokens': tokens,
            'billable_tokens': billable, 'cached_tokens': cached_tokens,
        }
