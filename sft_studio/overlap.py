"""Role-specific, per-turn overlap audit. Report positions and scores, never source text."""
from collections import Counter, defaultdict
from dataclasses import dataclass
import json

from .dialogue import opening_text
from .reports import write_report


@dataclass(frozen=True)
class Turn:
    line: int
    turn: int
    role: str
    text: str
    normalized: str


def _turns(path, role):
    from training.prepare_sft import key
    if path is None:
        if role == 'assistant':
            raise ValueError('Reserved benchmark prompts contain only user messages')
        from evaluation.benchmarks.sft import reserved_turns
        for index, prompt in enumerate(sorted(set(reserved_turns())), 1):
            yield Turn(index, 1, 'user', prompt, key(prompt))
        return
    with path.open(encoding='utf-8') as stream:
        for line, raw in enumerate(stream, 1):
            try:
                messages = json.loads(raw)['messages']
                if not isinstance(messages, list) or not messages:
                    raise ValueError
                counts = Counter()
                for message in messages:
                    name, text = message['role'], message['content']
                    if name not in ('system', 'user', 'assistant') or not isinstance(text, str) or not text.strip():
                        raise ValueError
                    if name == 'system' or role not in ('both', name):
                        continue
                    counts[name] += 1
                    if name == 'user' and counts[name] == 1:
                        text = opening_text(text)
                    yield Turn(line, counts[name], name, text, key(text))
            except (ValueError, TypeError, KeyError, RecursionError):
                raise ValueError(f'Invalid messages JSONL at line {line}') from None


def _vectors(path, texts):
    """Mean-pool a local embedding encoder. Reject truncation and degenerate vectors."""
    try:
        import torch
        from transformers import AutoModel, AutoTokenizer
    except ImportError as error:
        raise ValueError('Embeddings require torch and transformers') from error
    if not path.is_dir():
        raise ValueError('Specify an existing local embedding model directory')
    kwargs = dict(local_files_only=True, trust_remote_code=False)
    tokenizer = AutoTokenizer.from_pretrained(path, **kwargs)
    encoder = AutoModel.from_pretrained(path, use_safetensors=True, **kwargs).eval()
    limit = min(tokenizer.model_max_length, getattr(encoder.config, 'max_position_embeddings', 8192))
    vectors = []
    with torch.inference_mode():
        for i in range(0, len(texts), 16):
            inputs = tokenizer(texts[i:i+16], padding=True, truncation=False, return_tensors='pt')
            if inputs.input_ids.size(1) > limit:
                raise ValueError('A turn exceeds the encoder context. Use a longer-context encoder')
            hidden = encoder(**inputs).last_hidden_state.float()
            mask = inputs.attention_mask.unsqueeze(-1)
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)
            norm = pooled.norm(dim=1, keepdim=True)
            if not torch.isfinite(norm).all() or (norm <= 0).any():
                raise ValueError('Invalid encoder output')
            vectors.append(pooled / norm)
    return torch.cat(vectors)


def _grams(text, n):
    return {text[i:i+n] for i in range(len(text) - n + 1)}


def _matches(train, queries, args, same_file):
    exact, index = defaultdict(list), defaultdict(list)
    lengths = []
    for i, row in enumerate(train):
        exact[row.role, row.normalized].append(i)
        grams = _grams(row.normalized, args.ngram)
        lengths.append(len(grams))
        if len(grams) >= 8 or len(row.normalized) >= 12:
            for gram in grams:
                index[row.role, gram].append(i)
    vectors = None
    if args.embedding_model:
        texts = [r.text for r in train]
        if not same_file:
            texts.extend(r.text for r in queries)
        vectors = _vectors(args.embedding_model, texts)
    for j, query in enumerate(queries):
        scores = {i: {'exact': True} for i in exact.get((query.role, query.normalized), ())}
        grams = _grams(query.normalized, args.ngram)
        if len(grams) >= 8 or len(query.normalized) >= 12:
            hits = Counter(i for gram in grams for i in index.get((query.role, gram), ()))
            for i, count in hits.items():
                left, right = train[i].normalized, query.normalized
                if (left != right and min(len(left), len(right)) >= 12
                        and (left in right or right in left)):
                    scores.setdefault(i, {})['substring'] = True
                if min(lengths[i], len(grams)) < 8:
                    continue
                fraction = count / min(lengths[i], len(grams))
                if fraction >= args.threshold:
                    scores.setdefault(i, {})['containment'] = round(fraction, 6)
        if vectors is not None:
            similarity = vectors[:len(train)] @ vectors[j if same_file else len(train) + j]
            for i in (similarity >= args.cosine).nonzero().flatten().tolist():
                if train[i].role == query.role:
                    scores.setdefault(i, {})['cosine'] = min(1., round(float(similarity[i]), 6))
        for i in sorted(scores):
            if same_file and train[i].line >= query.line:
                continue
            yield dict(role=query.role, input_line=train[i].line, input_turn=train[i].turn,
                       reference_line=query.line, reference_turn=query.turn, evidence=scores[i])


def audit(args):
    if args.ngram > 12:
        raise ValueError('Use an n-gram length between 1 and 12')
    if not args.threshold:
        raise ValueError('Use a positive containment threshold')
    train = list(_turns(args.input, args.role))
    same_file = args.against is not None and args.input.samefile(args.against)
    queries = train if same_file else list(_turns(args.against, args.role))
    if not train or not queries:
        raise ValueError('No matching turns for the selected role')
    report = dict(input_turns=len(train), reference_turns=len(queries), matches=0,
                  methods=Counter(), role=args.role, ngram=args.ngram, threshold=args.threshold,
                  cosine=args.cosine if args.embedding_model else None)
    matched = set()

    def rows():
        for item in _matches(train, queries, args, same_file):
            report['matches'] += 1
            report['methods'].update(item['evidence'].keys())
            matched.add((item['reference_line'], item['role'], item['reference_turn']))
            if same_file:
                matched.add((item['input_line'], item['role'], item['input_turn']))
            yield item
    if args.output:
        write_report(args.output, rows())
    else:
        for _ in rows():
            pass
    report['matched_reference_turns'] = len(matched)
    report['reference_fraction'] = len(matched) / len(queries)
    return report
