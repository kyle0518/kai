"""Offline preview of answer-only SFT supervision, independent of the export gate."""
from .quality import duplicate_map


def cached_tokenizer(model):
    from training import qwen
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise ValueError('Token reports require the training environment with transformers') from exc
    tok = AutoTokenizer.from_pretrained(model, revision=qwen.revision_for(model),
                                        local_files_only=True, trust_remote_code=False)
    if not tok.chat_template or tok.eos_token_id is None:
        raise ValueError('Use a cached chat tokenizer with a template and EOS')
    return tok


def token_report(sessions, tok, limit, threshold, api_tokens):
    from training.prepare_sft import messages
    from training.train import encode

    result = dict(max_length=limit, uncached_api_tokens=api_tokens)
    for status in ('approved', 'pending'):
        # A pending or rejected duplicate cannot displace an approved conversation.
        subset = [s for s in sessions if s['status'] == status]
        canonical = duplicate_map(subset, threshold=threshold)
        stats = dict(sessions=len(subset), duplicates=0, invalid=0, over_length=0,
                     within_limit=0, prompt_tokens=0, supervised_tokens=0)
        for session in subset:
            if canonical[session['id']] != session['id']:
                stats['duplicates'] += 1
                continue
            try:
                example = encode(tok, messages(session))
            except ValueError:
                stats['invalid'] += 1
                continue
            if example.length > limit:
                stats['over_length'] += 1
                continue
            stats['within_limit'] += 1
            stats['prompt_tokens'] += len(example.prompt)
            stats['supervised_tokens'] += len(example.target)
        result[status] = stats
    target = result['approved']['supervised_tokens']
    result['api_tokens_per_1000_approved_target_tokens'] = round(api_tokens * 1000 / target, 2) if target else None
    return result
