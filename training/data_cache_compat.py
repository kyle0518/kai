"""Explicit data-only migration allowlists for checkpoints from 6415fe5 and ebe59e7.

Only these reviewed post-migration training sources may accept the corresponding
older source fingerprints; changes to the loss, optimizer, model or any other
signature fields still require a normal matched checkpoint.
"""
PRE_CACHE = {
    'train.py': 'faa909a7fb17771495dc15cd879729c5ad6cc24d53f2d0904045fd2c1625bd9a',
    'rl.py': '5742301590d860eae8b3c9e8b2b69428d23c8d47dc9a8ee5303f88758de93395',
}
TESTED = {
    'train.py': '19e01dd4f875a327cb460eb396514bafe7c44e76638b71f69f6a7e821a30acee',
    'rl.py': 'd46b06c55872209cb0a6ee8b3860d7b6abfd4b8c88cd434c3732df3937f25995',
    'data_cache.py': 'cb51225b206f5460901435a7cca182c5f191cf5ec2462e56aef834f6a8d2ab22',
}

# Training and token reader files whose output was verified against the earlier reader.
CPT_PREPARED = {
    'train.py': 'c19be3e7e715363d9fba9ebe1768c39c29c026da508f7b25681277104cd51447',
    'cpt_tokens.py': 'ea846066d081485fa9faf8310066386b40f2ecbdcdf06647e6a35d2584c84c46',
}


def pre_cpt_tokens_match(previous, current):
    from .data_cache import resume_matches

    if not isinstance(previous, dict):
        return False
    sources = current.get('source_sha256', {})
    used = ('train.py', 'cpt_tokens.py') if current.get('stage') == 'cpt' else ('train.py',)
    if (any(sources.get(name) != CPT_PREPARED[name] for name in used)
            or sources.get('data_cache.py') != TESTED['data_cache.py']):
        return False
    pre = dict(sources)
    pre.pop('cpt_tokens.py', None)
    pre['train.py'] = TESTED['train.py']
    return resume_matches(previous, dict(current, source_sha256=pre))
