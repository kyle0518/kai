"""Explicit checkpoint migration allowlists for reviewed equivalent paths.

Only these reviewed training sources can accept the listed older fingerprints.
Optimizer, loss, model and other signature fields must still agree.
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


# FSDP2's new optimizer kernels do not change existing AdamW FSDP2 or the
# ordinary single/DDP optimizer paths. Only those unchanged paths can bridge
# these exact source pairs; a distributed Adafactor/Muon checkpoint never can.
FSDP_OPTIMIZERS = {
    'train.py': (CPT_PREPARED['train.py'],
                 '4abca7def4612d610e841a8ab6640ea15e1770b44c6b2d656b956c62ce2dd8b3'),
    'full.py': ('81c524dff368bac539d0fee10ab3ea5df2a06553248706fe009dae9e9565450a',
                '3aecb48875ca4ddf2de9a1ceb82c717b40ac90a1a05f54a861dd33d3195280f2'),
    'optimizers.py': ('014e1d054ef74020a4084a6635f36e3d9e23fa994fdb1d159018d7784f02b17f',
                      '2f01c7ed3129099b0bfe3e8a95df212c29a102bde92ef7b543f1b58eb25d3ca2'),
}


def before_fsdp_optimizers(current):
    sources = current.get('source_sha256', {})
    if (sources.get('train.py') != FSDP_OPTIMIZERS['train.py'][1]
            or 'fsdp_optimizers.py' in sources
            or (current.get('distribution') == 'fsdp2' and current.get('optimizer') != 'torch-adamw-fp32-v1')):
        return None
    bridged = dict(sources)
    for name, (old, new) in FSDP_OPTIMIZERS.items():
        if name in sources:
            if sources[name] != new:
                return None
            bridged[name] = old
    return dict(current, source_sha256=bridged)


# Only training invocations with the legacy precision behavior can bridge
# from before the flags existed. Explicit CUDA precision settings are recorded
# with a TF32 value and precision.py digest and must match exactly.
PRECISION_DEFAULTS = {
    'train.py': (FSDP_OPTIMIZERS['train.py'][1],
                 '3dd15d6efc36d01973963c7853260be34c15f0e04c7b929f97de8cb7169b43ac'),
    'rl.py': (TESTED['rl.py'], 'bf505a142aa85ef8767358439036fa2be6f93757daec7ddc3fcf330bc052612a'),
}


def before_precision_flags(current):
    sources = current.get('source_sha256', {})
    if ('tf32' in current or 'precision.py' in sources
            or sources.get('train.py') != PRECISION_DEFAULTS['train.py'][1]):
        return None
    legacy = dict(sources)
    for name, (old, new) in PRECISION_DEFAULTS.items():
        if name in sources:
            if sources[name] != new:
                return None
            legacy[name] = old
    return dict(current, source_sha256=legacy)


# The pipeline changes microbatch execution only when enabled. An exact,
# reviewed serial trainer hash can be normalized before earlier migrations.
PIPELINE_SERIAL = ('3dd15d6efc36d01973963c7853260be34c15f0e04c7b929f97de8cb7169b43ac',
                   'd9bb354881491b67f7820450a1d91d75f21c92204ebf765fd2582cb829749e98')


def before_mp_pipeline(current):
    sources = current.get('source_sha256', {})
    old, new = PIPELINE_SERIAL
    if current.get('mp_pipeline') or 'mp_pipeline.py' in sources or sources.get('train.py') != new:
        return None
    return dict(current, source_sha256={**sources, 'train.py': old})


# The unified public flags normalize to the same runtime settings. The
# pipeline helper's only change here is hiding the legacy help option.
PARALLELISM_CLI = {
    'train.py': (PIPELINE_SERIAL[1], 'ff9c7f0c2f7df484afedeee1757409641f78bcca8dcde3b5cc64d8d119e21acb'),
    'rl.py': (PRECISION_DEFAULTS['rl.py'][1], 'a638529da50689c5f7647b69153ff6df0464616bdd700bd27d127bd8919d3660'),
    'mp_pipeline.py': ('d91ac98e4ef1f1bceba3143450614ad7330187e52bdb7026755e5f13376ab751',
                       '36fb6739aca493d4eb74153b710aa75b02085689829a75baa70b5987e1677cf1'),
}


def before_parallelism_cli(current):
    sources = current.get('source_sha256', {})
    used = sources.keys() & PARALLELISM_CLI.keys()
    if not used or any(sources[name] != PARALLELISM_CLI[name][1] for name in used):
        return None
    return dict(current, source_sha256={**sources, **{name: PARALLELISM_CLI[name][0] for name in used}})


# Recurrent MTP changes the loss only if enabled. The ordinary text
# objective retains its prior checkpoint contract on the exact reviewed pair.
RECURRENT_MTP_OFF = {
    'train.py': (PARALLELISM_CLI['train.py'][1],
                 '13a06fd6a0671b4a9fa2459f0d48d75869dcd55796dc5e6062c11e4c6e239ef6'),
    'full.py': (FSDP_OPTIMIZERS['full.py'][1],
                '71f20d8bebdd5321c9e2d67750a75a5c55edab98ee3995e0e171e394f206a2f9'),
}


def before_recurrent_mtp(current):
    sources = current.get('source_sha256', {})
    if (current.get('mtp') or 'mtp.py' in sources
            or sources.get('train.py') != RECURRENT_MTP_OFF['train.py'][1]):
        return None
    old = dict(sources)
    for name, (before, after) in RECURRENT_MTP_OFF.items():
        if name in sources:
            if sources[name] != after:
                return None
            old[name] = before
    return dict(current, source_sha256=old)



# Only the inference path changes in this exact LoopRes source pair. All
# training/validation still pass use_cache=False, so old state can resume.
LOOPRES_INFERENCE = (
    '639fbfd1fff905ffcdd5ec7a3bc7a9d1124eafe390ef8f91097a8c9a9a19945e',
    '960b9adcbf98ba964e2872c5fc6a29942c6f61c62ba54170a05a52611313a4df',
)


def before_loopres_inference(current):
    sources = current.get('source_sha256', {})
    old, new = LOOPRES_INFERENCE
    if (current.get('architecture', {}).get('architecture') != 'loopres'
            or sources.get('loop_res.py') != new):
        return None
    return dict(current, source_sha256={**sources, 'loop_res.py': old})


# Introducing DualLoop doesn't alter the Dense, original LoopRes or MoE
# training graphs or formats, including the original MP schedule. Bridge only
# the exact reviewed source pairs. Every other signature field still matches.
DUAL_LOOP_INTRO = {'architecture.py': ('b82857c44154aca405c2504b4906eeb3c8e6750e8a4bc87d6ce55b86cd898a2c',
                     'a7af3dd8dcaf737c8820e0602cb0a6e7a473245dbe3813140416d343b52e7968'),
 'architecture_config.py': ('eaa1548926c7be253637c254972f56e07187fe894f9eaa5e3014bd95ab06d51e',
                            '0d250239439282b38b9e5a3fe8e0df8f35f9a3424a9526ce83f77524e79b6abf'),
 'full.py': ('71f20d8bebdd5321c9e2d67750a75a5c55edab98ee3995e0e171e394f206a2f9',
             'a392c7986b6aefbef2a32667aa7f0bc85140d9ab2dd8067c76eca98c279bf0cf'),
 'mp_pipeline.py': ('36fb6739aca493d4eb74153b710aa75b02085689829a75baa70b5987e1677cf1',
                    '7a3a00bbd9ea082d54ad8e849e131194dfbd13f85db46eb6e41139a2c8ca09ae'),
 'train.py': ('13a06fd6a0671b4a9fa2459f0d48d75869dcd55796dc5e6062c11e4c6e239ef6',
              '4f8dab324328c4bb7152923c752a179c6f890430207b2ac7facc53767ee6c798')}


def before_dual_loop(current):
    if ((current.get('architecture') or {}).get('architecture', 'dense') not in ('dense', 'loopres', 'moe')
            or current.get('mp_pipeline') not in (None, 'two-slot-decoder-shared-head-v1')):
        return None
    sources = current.get('source_sha256', {})
    seen = DUAL_LOOP_INTRO.keys() & sources.keys()
    if 'train.py' not in seen or any(sources[key] != DUAL_LOOP_INTRO[key][1] for key in seen):
        return None
    return dict(current, source_sha256={**sources, **{key: DUAL_LOOP_INTRO[key][0] for key in seen}})


# The Notebook relay only changes how the launcher displays stdout. The
# distributed training group, scaling and backward path are unchanged.
NOTEBOOK_LAUNCHER = (
    '3485fed4ea2553e5795803c94b27c5b8fa1191607c9c10307d89ef9b8301d2c3',
    'b4ec623272afae50bef20accbc40a689a3f8e97daed26f27cdabc954d2bc65ab',
)


# When disabled, Gated Residual leaves the original graph, args and metadata
# intact. Migrate only the exact reviewed fingerprints; never add/drop weights
# or accept an off-to-on optimizer resume.
GATED_RESIDUAL_OFF = {
    'train.py': ('4f8dab324328c4bb7152923c752a179c6f890430207b2ac7facc53767ee6c798',
                 'c54611b716d2adc9b6fd2590c9dd8d391737c804c83b340e2dd036ccdd1a4498'),
    'architecture.py': ('a7af3dd8dcaf737c8820e0602cb0a6e7a473245dbe3813140416d343b52e7968',
                        'd9b12974006daa289b9b053cdde91e6f20d481db1426b2aefff7067fb903da91'),
    'architecture_config.py': ('0d250239439282b38b9e5a3fe8e0df8f35f9a3424a9526ce83f77524e79b6abf',
                               'cdc197b3ae5f32edda4469701b6609859b78f38d63de101d6d4c540281073168'),
    'full.py': ('a392c7986b6aefbef2a32667aa7f0bc85140d9ab2dd8067c76eca98c279bf0cf',
                'ab6b5e74b45c53c214019b6295db011800caa9d7f502a9fa5df2a46be2c23bed'),
}


def before_gated_residual(current):
    sources = current.get('source_sha256', {})
    seen = GATED_RESIDUAL_OFF.keys() & sources.keys()
    if (current.get('architecture', {}).get('gated_residual') or 'gated_residual.py' in sources
            or not seen or any(sources[name] != GATED_RESIDUAL_OFF[name][1] for name in seen)):
        return None
    return dict(current, source_sha256={**sources, **{name: GATED_RESIDUAL_OFF[name][0] for name in seen}})


def pre_cpt_tokens_match(previous, current):
    from .data_cache import resume_matches

    if not isinstance(previous, dict):
        return False
    sources = current.get('source_sha256', {})
    if sources.get('distributed.py') == NOTEBOOK_LAUNCHER[1]:
        prior = dict(current, source_sha256={**sources, 'distributed.py': NOTEBOOK_LAUNCHER[0]})
        if resume_matches(previous, prior) or pre_cpt_tokens_match(previous, prior):
            return True
    ungated = before_gated_residual(current)
    if ungated is not None and (resume_matches(previous, ungated) or pre_cpt_tokens_match(previous, ungated)):
        return True
    original = before_dual_loop(current)
    if original is not None and (resume_matches(previous, original) or pre_cpt_tokens_match(previous, original)):
        return True
    uncached = before_loopres_inference(current)
    if uncached is not None and (resume_matches(previous, uncached) or pre_cpt_tokens_match(previous, uncached)):
        return True
    ordinary = before_recurrent_mtp(current)
    if ordinary is not None:
        if resume_matches(previous, ordinary):
            return True
        current = ordinary
    legacy_cli = before_parallelism_cli(current)
    if legacy_cli is not None:
        if resume_matches(previous, legacy_cli):
            return True
        current = legacy_cli
    if (previous.get('mp_pipeline') or current.get('mp_pipeline')
            or 'mp_pipeline.py' in previous.get('source_sha256', {})
            or 'mp_pipeline.py' in current.get('source_sha256', {})):
        return False
    serial = before_mp_pipeline(current)
    if serial is not None:
        if resume_matches(previous, serial):
            return True
        current = serial
    defaults = before_precision_flags(current)
    if defaults is not None:
        if previous == defaults:
            return True
        current = defaults
    equivalent = before_fsdp_optimizers(current)
    if equivalent is not None:
        if previous == equivalent:
            return True
        current = equivalent
    sources = current.get('source_sha256', {})
    used = ('train.py', 'cpt_tokens.py') if current.get('stage') == 'cpt' else ('train.py',)
    if (any(sources.get(name) != CPT_PREPARED[name] for name in used)
            or sources.get('data_cache.py') != TESTED['data_cache.py']):
        return False
    pre = dict(sources)
    pre.pop('cpt_tokens.py', None)
    pre['train.py'] = TESTED['train.py']
    return resume_matches(previous, dict(current, source_sha256=pre))
