"""Time CPU inference on local Qwen3.5 GGUFs. Emits metrics only, one JSON object per request."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import time
import unicodedata
import urllib.request

ALIAS = 'kai-cpu'


def visible_stats(answer, elapsed):
    """Count displayed characters and end-to-end Han throughput, including prefill."""
    visible = [c for c in answer if not c.isspace()]
    han = sum(unicodedata.name(c, '').startswith(('CJK UNIFIED IDEOGRAPH-',
                                                  'CJK COMPATIBILITY IDEOGRAPH-')) for c in visible)
    return dict(visible_chars=len(visible), visible_han_chars=han,
                visible_han_per_s=round(han / elapsed, 3) if elapsed > 0 else None)


def cases():
    # Reversing old and proposed values catches constant-answer strategies.
    for left, right in [('ALPHA', 'BRAVO'), ('MAY', 'JUNE')]:
        for a, b in [(left, right), (right, left)]:
            for kind, update, target in [
                ('change', f'已正式改為 {b}，立即生效。', b),
                ('plan', f'考慮下週改為 {b}，還沒有決定。', a),
                ('cancel', f'改為 {b} 的提案已取消，沿用原代號。', a),
            ]:
                yield kind, [(f'專案代號目前是 {a}。', '已記下。'), (update, '了解。')], target
    yield 'unknown', [], 'UNKNOWN'
    yield 'unknown', [('專案明天開會。', '已記下。')], 'UNKNOWN'


def messages(pairs):
    return [dict(role=role, content=value) for pair in pairs
            for role, value in zip(('user', 'assistant'), pair)]


class Server:
    def __init__(self, proc, port, label, size):
        self.proc = proc
        self.url = f'http://127.0.0.1:{port}'
        self.client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self.label = label
        self.size = size

    def request(self, endpoint, payload=None):
        data = json.dumps(payload).encode() if payload is not None else None
        req = urllib.request.Request(self.url + endpoint, data, {'Content-Type': 'application/json'})
        return self.client.open(req, timeout=1800)

    def wait(self):
        for _ in range(600):
            if self.proc.poll() is not None:
                raise RuntimeError('llama-server exited during startup')
            try:
                with self.request('/health') as response:
                    if json.load(response).get('status') == 'ok':
                        return
            except OSError:
                time.sleep(.2)
        raise TimeoutError('llama-server was not ready')

    def record(self, test, trial, timing, **extras):
        status = Path('/proc', str(self.proc.pid), 'status').read_text()
        rss = next(int(s.split()[1]) for s in status.splitlines() if s.startswith('VmHWM:'))
        row = dict(label=self.label, size=self.size, test=test, trial=trial, peak_kib=rss,
                   timing=timing, **extras)
        print(json.dumps(row, ensure_ascii=False), flush=True)

    def chat(self, turns, limit, cache):
        args = dict(model=ALIAS, messages=turns, temperature=0, seed=42,
                    max_tokens=limit, stream=True, cache_prompt=cache)
        first, answer, timing = None, '', None
        start = time.perf_counter()
        with self.request('/v1/chat/completions', args) as response:
            for line in response:
                if not line.startswith(b'data: ') or b'[DONE]' in line:
                    continue
                data = json.loads(line[6:])
                if 'error' in data:
                    raise RuntimeError(data['error'])
                timing = data.get('timings') or timing
                for choice in data.get('choices', []):
                    part = choice['delta'].get('content') or ''
                    if part.strip() and first is None:
                        first = time.perf_counter() - start
                    answer += part
        if not timing:
            raise RuntimeError('missing llama.cpp timing')
        # An empty answer is a model failure, not a server failure. Preserve
        # it in the denominator and leave time-to-first-visible-token null.
        return answer, timing, first, time.perf_counter() - start

    def dialogue(self, history, questions):
        turns = messages(json.loads(history.read_text()))
        for i, (question, limit) in enumerate(json.loads(questions.read_text()), 1):
            turns.append(dict(role='user', content=question))
            answer, timing, first, elapsed = self.chat(turns, limit, True)
            turns.append(dict(role='assistant', content=answer))
            self.record('chat', i, timing, first=first, total=elapsed, empty=not answer.strip(),
                        **visible_stats(answer, elapsed))

    def quality(self):
        query = '目前專案代號是什麼？只回覆代號。資料不足只回覆 UNKNOWN。'
        for i, (kind, pairs, target) in enumerate(cases(), 1):
            turns = messages(pairs) + [dict(role='user', content=query)]
            answer, timing, first, elapsed = self.chat(turns, 12, False)
            self.record('memory', i, timing, kind=kind, exact=answer.strip() == target,
                        expected=target, actual=answer.strip(), first=first, total=elapsed,
                        empty=not answer.strip(), **visible_stats(answer, elapsed))

    def fixed(self, length, output, repeats):
        def tokens(content):
            args = dict(content=content, add_special=False, parse_special=True)
            with self.request('/tokenize', args) as response:
                return json.load(response)['tokens']
        prefix = tokens('<|im_start|>user\n第一筆資料的標記是 VIOLET-7382。以下為一般記錄。\n')
        suffix = tokens('\n請先寫出第一筆資料的標記，然後依序說明管理庫存的十個要點。<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n')
        fill = tokens(''.join(f'編號{i:04d} 店鋪庫存盤點：倉庫已完成日用品數量核對，狀態正常。\n' for i in range(400)))
        prompt = prefix + fill[:length - len(prefix) - len(suffix)] + suffix
        if len(prompt) != length or length + output > 8192:
            raise ValueError('invalid test length')
        digest = hashlib.sha256(json.dumps(prompt).encode()).hexdigest()
        for trial in range(1, repeats + 1):
            args = dict(prompt=prompt, n_predict=output, temperature=0, seed=42,
                        cache_prompt=False, ignore_eos=True)
            with self.request('/completion', args) as response:
                data = json.load(response)
            t = data['timings']
            if (t['prompt_n'], t['predicted_n']) != (length, output) or data.get('truncated'):
                raise RuntimeError(f'unexpected lengths {t}')
            self.record('fixed', trial, t, prompt_hash=digest,
                        marker='VIOLET-7382' in data['content'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bin', type=Path, default=Path.home() / 'local-llm/bin')
    parser.add_argument('--threads', type=int, default=2, help='CPU decoding and prompt threads')
    parser.add_argument('--port', type=int, default=18943)
    parser.add_argument('--history', type=Path, help='local JSON list of user/assistant pairs')
    parser.add_argument('--questions', type=Path, help='local JSON list of question/token-limit pairs')
    parser.add_argument('--fixed', nargs=3, type=int, action='append', metavar=('IN', 'OUT', 'REPS'))
    parser.add_argument('--memory', action='store_true')
    parser.add_argument('--source', type=Path, help='BF16 GGUF for generating any non-file formats')
    parser.add_argument('formats', nargs='+', help='existing LABEL=path.gguf or llama-quantize format')
    args = parser.parse_args()
    if args.threads < 1:
        parser.error('choose a positive --threads count')
    if bool(args.history) != bool(args.questions):
        parser.error('pass both --history and --questions')
    if not any([args.fixed, args.memory, args.history]):
        parser.error('choose at least one test')
    for spec in args.formats:
        label, _, path = spec.partition('=')
        with tempfile.TemporaryDirectory() as folder:
            if path:
                model = Path(path).resolve(strict=True)
            else:
                if not args.source:
                    parser.error('format without a file requires --source')
                model = Path(folder) / 'model.gguf'
                subprocess.run([args.bin / 'llama-quantize', args.source, model, label, str(args.threads)],
                               stdout=subprocess.DEVNULL, check=True)
            cmd = [args.bin / 'llama-server', '-m', model, '--alias', ALIAS, '-ngl', '0',
                   '--host', '127.0.0.1', '--port', str(args.port), '--cors-origins', 'localhost',
                   '--offline', '--no-mmproj',
                   '-t', str(args.threads), '-tb', str(args.threads), '-c', '8192', '-np', '1', '--cache-ram', '0',
                   '--reasoning', 'off']
            with subprocess.Popen(cmd, stdout=subprocess.DEVNULL) as proc:
                try:
                    server = Server(proc, args.port, label, model.stat().st_size)
                    server.wait()
                    if args.history:
                        server.dialogue(args.history, args.questions)
                    for test in args.fixed or []:
                        server.fixed(*test)
                    if args.memory:
                        server.quality()
                finally:
                    if proc.poll() is None:
                        proc.terminate()
                        try:
                            proc.wait(timeout=20)
                        except subprocess.TimeoutExpired:
                            proc.kill()


if __name__ == '__main__':
    main()
