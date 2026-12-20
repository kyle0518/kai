"""Explicit data-only migration allowlist for checkpoints from main 6415fe5.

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
