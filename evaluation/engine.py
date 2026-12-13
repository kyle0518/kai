"""Local llama.cpp inference, with exact candidate scoring before sampling."""
import hashlib
import json
import math
from pathlib import Path
import time
import urllib.request


class OverBudget(Exception):
    """The rendered prompt and the requested answer would exceed the window."""


def candidate_scores(scores):
    if not scores or not all(math.isfinite(v) for v in scores.values()):
        raise ValueError('Missing or nonfinite candidate log probability')
    best = max(scores, key=scores.get)
    offset = scores[best]
    normalizer = offset + math.log(sum(math.exp(x - offset) for x in scores.values()))
    return dict(prediction=best, logp=scores,
                conditional_p={s: math.exp(x - normalizer) for s, x in scores.items()})


def read_probs(response):
    steps = response.get('completion_probabilities') or []
    if not steps or not steps[0].get('top_logprobs'):
        return {}
    return {item['id']: item['logprob'] for item in steps[0]['top_logprobs']}


class LocalEngine:
    def __init__(self, port):
        self.base = f'http://127.0.0.1:{port}'
        self.client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self.info = self.identity()
        self.candidates = {}

    def request(self, path, **payload):
        data = json.dumps(payload).encode() if payload else None
        req = urllib.request.Request(self.base + path, data, {'Content-Type': 'application/json'})
        with self.client.open(req, timeout=1800) as stream:
            return json.load(stream)

    def identity(self):
        props = self.request('/props')
        meta = self.request('/v1/models')['data'][0]['meta']
        return dict(weights=Path(props['model_path']).name, quant=meta['ftype'],
                    context=props['default_generation_settings']['n_ctx'], vocab=meta['n_vocab'],
                    build=props.get('build_info'),
                    template_sha256=hashlib.sha256(props['chat_template'].encode()).hexdigest())

    def tokenize(self, text, prompt=False):
        return self.request('/tokenize', content=text, add_special=prompt, parse_special=prompt)['tokens']

    def encode_candidate(self, text):
        if text not in self.candidates:
            tokens = self.tokenize(text)
            if not tokens:
                raise ValueError('Empty candidate')
            self.candidates[text] = tokens
        return self.candidates[text]

    def complete(self, prompt, count, top):
        # No grammar, bias, or truncation of the sampling distribution.
        response = self.request('/completion', prompt=prompt, n_predict=count,
                                n_probs=top, post_sampling_probs=False, temperature=0.0,
                                top_k=0, top_p=1.0, min_p=0.0, repeat_penalty=1.0,
                                presence_penalty=0.0, frequency_penalty=0.0,
                                seed=42, cache_prompt=False, stream=False)
        if response.get('truncated') or response.get('tokens_evaluated', len(prompt)) != len(prompt):
            raise RuntimeError('llama.cpp changed the input length')
        return response

    def likelihood(self, prompt, candidates, first):
        """Sum chain-rule log probabilities, sharing the common prefix of candidates."""
        scores = dict.fromkeys(candidates, 0.0)
        prefixes = {}
        for label in candidates:
            ids = self.encode_candidate(label)
            for i, token in enumerate(ids):
                prefixes.setdefault(tuple(ids[:i]), []).append((label, token))
        for prefix, targets in prefixes.items():
            probs = {} if prefix else read_probs(first)
            needed = {token for _, token in targets}
            for top in ([128] if prefix else []) + [2048, self.info['vocab']]:
                if needed <= probs.keys():
                    break
                probs = read_probs(self.complete(prompt + list(prefix), 1, top))
            if not needed <= probs.keys():
                raise RuntimeError(f'Incomplete log probabilities for token IDs {needed - probs.keys()}')
            for label, token in targets:
                scores[label] += probs[token]
        return candidate_scores(scores)

    def infer(self, req, options, generate):
        history = list(req.get('history', []))
        outputs, metrics = [], []
        ll = None
        for i, text in enumerate(req['turns']):
            history.append(dict(role='user', content=text))
            rendered = self.request('/apply-template', messages=history,
                                    chat_template_kwargs={'enable_thinking': False})['prompt']
            prompt = self.tokenize(rendered + req.get('assistant_prefix', ''), prompt=True)
            n = req['max_tokens'] if generate else 1
            budget = max([n] + [len(self.encode_candidate(c)) for c in options])
            limit = min(self.info['context'], req.get('context', self.info['context']))
            if len(prompt) + budget > limit:
                raise OverBudget(f'turn {i + 1}: {len(prompt)} + {budget} > {limit}')
            start = time.monotonic()
            result = self.complete(prompt, n, 128 if options else 0)
            elapsed = time.monotonic() - start
            metrics.append(dict(prompt_tokens=len(prompt), elapsed_s=round(elapsed, 4),
                                stop=result.get('stop_type'), timings=result.get('timings', {})))
            if options:
                ll = self.likelihood(prompt, options, result)
            if generate:
                answer = result['content']
                outputs.append(answer)
                history.append(dict(role='assistant', content=answer))
        return dict(answers=outputs, likelihood=ll, calls=metrics)
