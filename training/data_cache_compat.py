"""Explicit checkpoint migration allowlists for reviewed equivalent paths.

Only these reviewed training sources can accept the listed older fingerprints.
Optimizer, loss, model and other signature fields must still agree.
"""
PRE_CACHE = {
    'train.py': 'faa909a7fb17771495dc15cd879729c5ad6cc24d53f2d0904045fd2c1625bd9a',
    'rl.py': '5742301590d860eae8b3c9e8b2b69428d23c8d47dc9a8ee5303f88758de93395',
}
TESTED = {
    'train.py': 'e4c8159ad189c1eaed7610a3d52d2e92da6c019981e344503ef58080ff3e254d',
    'rl.py': 'd46b06c55872209cb0a6ee8b3860d7b6abfd4b8c88cd434c3732df3937f25995',
    'data_cache.py': '1f027baeab25aa5fbf57a5a3eac08fdb74dd0bb00105c8876bd0505cde1ebd84',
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



# Introducing DualLoop didn't alter the Dense training graph or format, including the original MP schedule. Bridge only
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
    if ((current.get('architecture') or {}).get('architecture', 'dense') != 'dense'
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


# PLE is opt-in. Existing checkpoints may bridge the exact reviewed PLE-off
# trainer/backbone hashes; PLE index and weights are never silently migrated.
PLE_OFF = {
    'train.py': ('c54611b716d2adc9b6fd2590c9dd8d391737c804c83b340e2dd036ccdd1a4498',
        'c0051d7868ec41fa5447aa0a3abcb26a1f33a71d376afebac975a982c6170d58'),
    'full.py': ('ab6b5e74b45c53c214019b6295db011800caa9d7f502a9fa5df2a46be2c23bed',
        '331c1f01559489548de9da560000b1b9b21105c70f838f9db52eeda417adfb4b'),
    'architecture.py': ('d9b12974006daa289b9b053cdde91e6f20d481db1426b2aefff7067fb903da91',
        '97981b5f6afca1d334a93114c22b682de9e9acf28e9ba94b0647cd73311b1b24'),
    'dual_loop.py': ('b81b1225eec98973b1deaa62ff62fb9a46a922c727342a7992195be2217bb590',
        '3182dfa14cd4f65617fb89a08b6b3869373e17308b7009f3842b61c39f8a576c'),
}


def before_ple(current):
    src = current.get('source_sha256', {})
    changed = src.keys() & PLE_OFF.keys()
    if (current.get('ple') or 'ple.py' in src or 'ple_config.py' in src or 'train.py' not in changed
            or any(src[name] != PLE_OFF[name][1] for name in changed)):
        return None
    return dict(current, source_sha256={**src, **{name: PLE_OFF[name][0] for name in changed}})


# Public Loop name only: no weight, execution or serialized identity change.
LOOP_NAME_ONLY = {
    'train.py': ('ebd8b01f041a8ae608e52f3e1606b9b78d7ae933964f14bc4094a99ef2571735',
        '059190d99e15c6b3795d83b0afd3152a933701afa3bf98fb642916971f9d8ca8'),
    'architecture.py': ('6cf2d99841ccdc9da8c0ce4e8edd16dbd8abd7960febba582125f63c97b045ba',
        '6582cf4ca2c7172bba1d4db481effb264eb9660fecc235395b9fcfcf7f129b8a'),
    'architecture_config.py': ('699f97215bdda5f4143f2b31f45a28a3a86eff7b90b4e35c6853f0fe982bcf6c',
        '6aca17b81999c6c4c6119bf5c10619fe7fd7985b95c8fdb99676b8cbe586b349'),
    'dual_loop.py': ('f2249691323420606c83720958b27e06c9c48446de35a358801a81c4aa85626c',
        'dec1fa76e499e59268a938614e862e02ac2a7692e603b82636651d5301db8426'),
    'full.py': ('55c3b4be95899a19b433658fc8a3b42b5e8d012341b6dff3bf72b3efb74bfa1a',
        '7271f67ac6585db435d59554d220bd38e8f1ce0f3a29e0fe6baa594496174090'),
    'ple_config.py': ('39114c9f4b7ba61f9d078e3764aa97612504ad9fdeb696d65ca6a7244a4c634a',
        '27131ebfc51ac676695d4a8bf17d1e74446a8393cf3607c3ed62bf6755b0a543'),
    'mp_dual.py': ('87480f830bb9f72cd3a1f909bea282fa27200d5e0a9624ea422fcda72e66ef0d',
        '343bb4036b3d93945bb91cfb96331c4a18bcc2a548d61b0792502e0445f2b270'),
}

def before_loop_name(current):
    src = current.get('source_sha256', {})
    seen = src.keys() & LOOP_NAME_ONLY.keys()
    if not seen or any(src[name] != LOOP_NAME_ONLY[name][1] for name in seen):
        return None
    if current.get('architecture', {}).get('architecture') == 'loop':
        return None  # Never confuse the retired architecture with the renamed one.
    return dict(current, source_sha256={**src, **{name: LOOP_NAME_ONLY[name][0] for name in seen}})


# The model package changes module locations and shares the decoder execution
# code, not parameter names, schedules or objectives. Bridge only the release
# immediately before the refactor, then check every other signature field.
MODEL_PACKAGE = {
    'architecture.py': ('6582cf4ca2c7172bba1d4db481effb264eb9660fecc235395b9fcfcf7f129b8a',
        'f158e65de0c9aecde87a0e6554e8463fce378536e726cd6620447411ac748446'),
    'dual_loop.py': ('dec1fa76e499e59268a938614e862e02ac2a7692e603b82636651d5301db8426',
        '563d10ace3ccb8dcb2f9fdab75f056fc94eef97b984ef46696b84521b19daae6'),
    'ple.py': ('2fa56caaef23885650b4cb4bf2e080c6c5a96b2f534a5740cd5a5402ffc38579',
        'edad788a5432d9740d22c79e09f6f00b90d35c85f0ec52d22424d0257b466ddd'),
    'forward.py': (None,
        '49b7aa5f51f75d5ed44f9f08c68a766bfa9d5e81f1e0ef9d33c34c25d7a87dbc'),
    'full.py': ('7271f67ac6585db435d59554d220bd38e8f1ce0f3a29e0fe6baa594496174090',
        'fbec756a0d43e65a51ce27f164226a958ef4547ed8e6fc00c8c8a2838af647de'),
    'rl.py': ('0e8e6a90263ca543501f5d2df051a7716ce11abb5fe51fa4d317248e3246c393',
        'b3d50b9509b523c8b5258f83604a9e60e3d90fd7e2d52865aff05db47aec75a0'),
    'train.py': ('059190d99e15c6b3795d83b0afd3152a933701afa3bf98fb642916971f9d8ca8',
        '032421a86bcb7f6d74d035d4baef2b67d805b3298122a97a199dfe53f89553c9'),
}


def before_model_package(current):
    sources = current.get('source_sha256', {})
    required = {'architecture.py', 'forward.py', 'full.py',
                'rl.py' if current.get('stage') == 'rl' else 'train.py'}
    seen = sources.keys() & MODEL_PACKAGE.keys()
    if not required <= seen or any(sources[name] != MODEL_PACKAGE[name][1] for name in seen):
        return None
    if current.get('architecture', {}).get('architecture') == 'loop':
        return None  # Retired checkpoints with this stored spelling stay incompatible.
    prior = dict(sources)
    for name in seen:
        before = MODEL_PACKAGE[name][0]
        if before is None:
            prior.pop(name)
        else:
            prior[name] = before
    return dict(current, source_sha256=prior)


# An unchanged feature selection and stage use the same forward and optimizer.
# Bridge only the reviewed switch-only source pair, never drop checkpoint fields.
POSITIVE_SWITCHES = {
    'train.py': ('032421a86bcb7f6d74d035d4baef2b67d805b3298122a97a199dfe53f89553c9',
        '029a2a9da8174cb98be9639cd24c0dfd1638d0ea9498f8d1446f04ae29b63c4c'),
    'full.py': ('fbec756a0d43e65a51ce27f164226a958ef4547ed8e6fc00c8c8a2838af647de',
        'fadf24ef7b21d360cf0c9ab2752cbca6e445c8110c43dbe5ab5b06dd66801f98'),
    'ple_config.py': ('27131ebfc51ac676695d4a8bf17d1e74446a8393cf3607c3ed62bf6755b0a543',
        'eb43a35be81ba5075aef1d2a7788a0f6fe9daddea635ec3c06dd36e6a59dc951'),
}


def before_positive_switches(current):
    sources = current.get('source_sha256', {})
    required = {'full.py'} if current.get('stage') == 'rl' else {'full.py', 'train.py'}
    changed = sources.keys() & POSITIVE_SWITCHES.keys()
    if not required <= changed or any(sources[name] != POSITIVE_SWITCHES[name][1] for name in changed):
        return None
    return dict(current, source_sha256={**sources, **{
        name: POSITIVE_SWITCHES[name][0] for name in changed}})


# Reporting detached NTP/MTP components does not change the optimizer objective.
# Bridge only the exact source pairs for the serial and distributed paths.
MTP_LOSS_METRICS = {
    'train.py': (POSITIVE_SWITCHES['train.py'][1],
                 '281cd64ff4f1dd99e2a9253797612c7c4d6650134cddac37eae1af8f3cc123da'),
    'distributed.py': (NOTEBOOK_LAUNCHER[1],
                       'bffc3a3b0dc4da04e322e69ecd87fd0765b4bd768a4d93ad6ab25084110f54a1'),
    'mtp.py': ('ca318b96680badf9b51d1a7a6a54b2ec0ef2a14be7d4f0cee0df356924787452',
               'bda65eea4c4e6b1dc7a0422a0b78013af29191f9ce45f725d4677e2ba1c2ae53'),
}


def before_mtp_loss_metrics(current):
    src = current.get('source_sha256', {})
    changed = MTP_LOSS_METRICS.keys() & src.keys()
    if 'train.py' not in changed or any(src[name] != MTP_LOSS_METRICS[name][1] for name in changed):
        return None
    return dict(current, source_sha256={**src, **{name: MTP_LOSS_METRICS[name][0] for name in changed}})


# Warmup is opt-in. When disabled, the exact preceding training sources
# used the same optimizer step sizes and can still resume without migration.
LR_WARMUP = {
    'train.py': (MTP_LOSS_METRICS['train.py'][1],
                 '06301471c224faff9a2b74978e6a3b55bc47ee1e3d8e53ac794a5653470293bf'),
    'rl.py': (MODEL_PACKAGE['rl.py'][1],
              'c95e8457ca0d2b578cfe1bbee0d615a804ebc8add28b72968487f26a95d284df'),
}


def before_lr_warmup(current):
    src = current.get('source_sha256', {})
    changed = LR_WARMUP.keys() & src.keys()
    if (current.get('warmup_steps') or 'lr_schedule.py' in src or 'train.py' not in changed
            or any(src[name] != LR_WARMUP[name][1] for name in changed)):
        return None
    return dict(current, source_sha256={**src, **{name: LR_WARMUP[name][0] for name in changed}})


# Automatic warmup adds a policy only for new automatic runs. Previously
# recorded fixed-step schedules and disabled warmup remain identical.
AUTO_LR_WARMUP = {
    'train.py': (LR_WARMUP['train.py'][1],
                 '68156e23ae703f742dcb5a857fdb17b28e98dbb79e96ba0db135678b186b217e'),
    'rl.py': (LR_WARMUP['rl.py'][1],
              '90d19095d3aedba5991eaf0d2f0bdc7a0b22f046531aaa256cf8c3b3d93dde33'),
    'lr_schedule.py': ('ba07b60597465d1ffe63ecb5b2875198be01280497b74b60d1735da75f78cff8',
                       'd4a53930da32859b408f1f345d8df27521df30892025087bb37c7a45bb93c33d'),
}


def before_auto_lr_warmup(current):
    src = current.get('source_sha256', {})
    changed = AUTO_LR_WARMUP.keys() & src.keys()
    if ('warmup_plan_updates' in current or 'train.py' not in changed
            or any(src[name] != AUTO_LR_WARMUP[name][1] for name in changed)):
        return None
    return dict(current, source_sha256={**src, **{name: AUTO_LR_WARMUP[name][0] for name in changed}})


# Only fresh PLE layouts and sampled MTP policies use the new defaults.
# The exact previous v1 PLE shape and fixed MTP objective can still resume.
MODEL_FEATURE_DEFAULTS = {
    'train.py': ('68156e23ae703f742dcb5a857fdb17b28e98dbb79e96ba0db135678b186b217e',
                 '7b6d76faac6f85b3007ce133775fdd1ad20c3b24d0950513f3a3c621f50cf9f5'),
    'full.py': ('9502a22d9dfe7a4fddda5997616cdd64b1398eaf0d674724db0b86e60628dcce',
                '5054b5c82b7fe868035a318d2a29cb7432cd4257297b929e2aed8a94ecb176ac'),
    'distributed.py': ('bffc3a3b0dc4da04e322e69ecd87fd0765b4bd768a4d93ad6ab25084110f54a1',
                       '2899a72c8f185009d8185fd8a4a4df848c53b814908da76b43101f61ce92ea52'),
    'mtp.py': ('bda65eea4c4e6b1dc7a0422a0b78013af29191f9ce45f725d4677e2ba1c2ae53',
               '64054f92123437c7d4bced638d91768afe01f1b3e37bafc5429f3ee573ae9f35'),
    'ple.py': ('da2738a2f28d376dee4a1b60ce5efe798a1db09603567e344cda58bd01b31ecb',
               'ea79efd313bdc3218d19852b3a0b75cefe9cc89796a7a3087ab0419da39bf080'),
    'ple_config.py': ('eb43a35be81ba5075aef1d2a7788a0f6fe9daddea635ec3c06dd36e6a59dc951',
                      'c237fc363aee77dc8aa7d7e9b8625c72893f6e5ca724fc1ea9c30e85d6982021'),
    'forward.py': ('e1a48e1770a97ce54d9d801335f9898dec1b0f2f0489d5bad889d2f0fc797e62',
                   'd63d07ac8f136f4115a48d92ad63d56600ccb3eff32c51ee1d99d1fea98eef41'),
    'dual_loop.py': ('ee9e0a5a0910a81a22e88ae6e7d22ba9472ccc649a561b82b332cee7b392df67',
                     '7b65c02410a84b187e61791266af4b990a8e05aa3784a20fc71325c40f19cf89'),
}


def before_model_feature_defaults(current):
    src = current.get('source_sha256', {})
    changed = MODEL_FEATURE_DEFAULTS.keys() & src.keys()
    ple, mtp = current.get('ple'), current.get('mtp')
    if 'train.py' not in changed or any(src[name] != MODEL_FEATURE_DEFAULTS[name][1] for name in changed):
        return None
    if ple and (ple.get('version') != 1 or not {'ple.py', 'ple_config.py'} <= changed):
        return None
    if 'mtp_config.py' in src or (mtp and (mtp.get('sampling') or 'mtp.py' not in changed)):
        return None
    return dict(current, source_sha256={**src, **{name: MODEL_FEATURE_DEFAULTS[name][0] for name in changed}})


# WSD and Lion are opt-in. For checkpoints that use neither, the exact
# preceding sources used the same schedule and optimizer, including warmup.
WSD_LION = {
    'train.py': ('12b767f605f48cec9bec82f56fdb6259d4f1d140c6131004d395d5fcada4e9dc',
                 '1d6b1314b464c3afb197a488c42aad2bbdbe98978e7dc48cf16a5b886ded4cd9'),
    'rl.py': ('e9494bb59ba4251aaf2395f34a324cfdd0ede7873ee31ae49570184bafeeba48',
              '4a89b5c5970e35199b9bfdb7fbd41b220411e0046dfe6cd415e8eb20491827f7'),
    'full.py': ('024dbb9cc7b4b4532099ab892b2b1e865c8b6fd1ca5f21c2b3e95cf3166f600b',
                'fbc4784d62ef198a805e6327cf64bb0844ef0a9aac8f35754b994ef2c3be386b'),
}


def before_wsd_lion(current):
    src = current.get('source_sha256', {})
    changed = WSD_LION.keys() & src.keys()
    if (current.get('lr_schedule') is not None or current.get('optimizer') == 'kai-lion-fp32-v1'
            or not {'train.py', 'full.py'} <= changed
            or any(src[name] != WSD_LION[name][1] for name in changed)):
        return None
    return dict(current, source_sha256={**src, **{name: WSD_LION[name][0] for name in changed}})


# Mixing is opt-in. These exact source pairs keep existing optimizer states resumable.
MIX_OPTIMIZER = {
    'train.py': ('1d6b1314b464c3afb197a488c42aad2bbdbe98978e7dc48cf16a5b886ded4cd9',
                  '7638c1e4a2e6f9b20d461e6ba8ca13551182953d3d19569d1c7e436002365597'),
    'full.py': ('fbc4784d62ef198a805e6327cf64bb0844ef0a9aac8f35754b994ef2c3be386b',
                 'fa62abd65c9baf0e82eac6a7e252941030e2165117c4ee38ddaa03a4a2cc514c'),
    'precision.py': ('ac1ca92bfefecc7d948aa03f5092a444b6b82eac440063eca1253c76376b7774',
                      '08022baa1e245a3f8e010c3e94c003a7dac148e699a5f1bf1d2a107c0f0f9233'),
}


def before_mix_optimizer(current):
    if current.get('optimizer') == 'kai-mixed-optimizer-fp32-v1':
        return None
    src = current.get('source_sha256', {})
    changed = MIX_OPTIMIZER.keys() & src.keys()
    if not changed or any(src[name] != MIX_OPTIMIZER[name][1] for name in changed):
        return None
    return dict(current, source_sha256={**src, **{name: MIX_OPTIMIZER[name][0] for name in changed}})


# On CPU and native BF16 the update is unchanged; allow exact previous hashes.
MUON_FP32 = {
    'full.py': ('fa62abd65c9baf0e82eac6a7e252941030e2165117c4ee38ddaa03a4a2cc514c',
                '7b41dc2e6cf61ea9cbe327356bc0179b67d0b7dcd5abde86b847cac172798d52'),
    'train.py': ('7638c1e4a2e6f9b20d461e6ba8ca13551182953d3d19569d1c7e436002365597',
                 'b1a26c19fff53f198a51adcb229aff2dbfb559b27853853bfc3029a50c5c69a8'),
    'precision.py': ('08022baa1e245a3f8e010c3e94c003a7dac148e699a5f1bf1d2a107c0f0f9233',
                     '503d6c3bcef0bbd8ad1f531d64a76d5abb4303b8a83ccc652172170def344c33'),
    'optimizers.py': ('e6205742e1fe3763adb06cfc538bae3e61ed20f408f382fc3494474c606c89c5',
                      'e8370dd19d01bd42b10477fa8c1c9f4d8445686535283124aa31089ffa2d1d12'),
    'mixed_optimizer.py': ('b15f98cb5ef829938709f3778e139d89b5d09ab123dc36ce47bea474f9a86859',
                           '1533fff26b5545854a229386b077b29fc7e7063b33cb7ba7b8edcce16df2e9e8'),
    'fsdp_optimizers.py': ('7c933b5d01f3b728b75a38c681dcf8ea63a7aeafd2a7db604fc30fb41c261469',
                           'bb3e9e5174ee1b9cfeb9b12ca0cbfed3824e8fe88d8807588285dd807ef21d4e'),
}


def before_muon_fp32(current):
    if current.get('muon_compute_dtype') is not None:
        return None
    src = current.get('source_sha256', {})
    used = MUON_FP32.keys() & src.keys()
    if not used or any(src[name] != MUON_FP32[name][1] for name in used):
        return None
    return dict(current, source_sha256={**src, **{name: MUON_FP32[name][0] for name in used}})



# Skipping is opt-in; without it attempt == step and optimizer/data order are unchanged.
# Bridge only the exact reviewed trainer fingerprint; the saved attempt cursor is additive.
SKIP_BAD_BATCH = {
    'train.py': (MUON_FP32['train.py'][1],
                 '440d5bc019f4b8b95d28fc144033f3c4dae31ce9d8f1c6c6095775f4b1e64b48'),
}


def before_skip_bad_batch(current):
    sources = current.get('source_sha256', {})
    old, new = SKIP_BAD_BATCH['train.py']
    if sources.get('train.py') != new:
        return None
    return dict(current, source_sha256={**sources, 'train.py': old})


BAD_BATCH_SAFETY = {
    'train.py': (SKIP_BAD_BATCH['train.py'][1],
                 '2acd67a5dfb3b1d0710e16e6104a6c174c21230cb015a51ddfcf945076e2428a'),
}


def before_bad_batch_safety(current):
    sources = current.get('source_sha256', {})
    old, new = BAD_BATCH_SAFETY['train.py']
    if sources.get('train.py') != new:
        return None
    return dict(current, source_sha256={**sources, 'train.py': old})


# Terminal phase metadata is additive; ordinary updates and optimizer state are unchanged.
# Bridge only the exact reviewed source pairs, including RL's independent attempt cursor.
FINALIZE_RECOVERY = {
    'train.py': ('667d502a606c671c9ddc50f08f42e7c6a40a09ba057895302d2d7f2c492d679f',
                 'c23b02da8bc36c6d63681a9dbf27aa10136623b38c2fd244a2a488e29950fe6f'),
    'full.py': ('86005a3c1a6736bf7d061d96f59488f4fe43332b102f4c1fdb743b32cde144a2',
                'ebf782ff2cacbfd8c1e9681a0973ee3e09c42b21452a75d5adac7add80971636'),
    'rl.py': ('4a89b5c5970e35199b9bfdb7fbd41b220411e0046dfe6cd415e8eb20491827f7',
              '012bc554cf0775d4ea67041230fd604454bba253cbcd32df351e29cd2a66ff70'),
}


def before_finalize_recovery(current):
    sources = current.get('source_sha256', {})
    changed = sources.keys() & FINALIZE_RECOVERY.keys()
    # RL records rl.py/sft.py rather than the full trainer's train.py key.
    # Every recognized source that is present must match the exact reviewed new
    # hash; the caller additionally requires an exact signature match or another
    # established compatibility chain, so a partial/unknown change is not ignored.
    if not changed or any(sources[name] != FINALIZE_RECOVERY[name][1] for name in changed):
        return None
    return dict(current, source_sha256={**sources, **{
        name: FINALIZE_RECOVERY[name][0] for name in changed}})


# Periodic validation and best-checkpoint selection do not change optimizer
# updates or data order. Bridge only the exact reviewed trainer fingerprint.
PERIODIC_VALIDATION = {
    'train.py': ('4664e86e8d44fcc1b9d7fca76e6c1491e458474ce3eb88fabfc70bb971feea5d',
                 '3dc73af84459cb617e6d925e4233fa3f2c92cb84da6d8f1e40029ad3ca01fcfc'),
}


def before_periodic_validation(current):
    sources = current.get('source_sha256', {})
    old, new = PERIODIC_VALIDATION['train.py']
    if sources.get('train.py') != new:
        return None
    return dict(current, source_sha256={**sources, 'train.py': old})


# Automatic validation scheduling only changes when validation runs, not
# optimizer updates or data order. Bridge the exact reviewed trainer pair.
AUTO_VALIDATION = {
    'train.py': (PERIODIC_VALIDATION['train.py'][1],
                 '5160ed6b098a0874f394b0c63f7ebf3c34398e3281c2d05de6f47274f7d17b5f'),
}


def before_auto_validation(current):
    sources = current.get('source_sha256', {})
    old, new = AUTO_VALIDATION['train.py']
    if sources.get('train.py') != new:
        return None
    return dict(current, source_sha256={**sources, 'train.py': old})


# Validation now accumulates on CPU/CUDA and reads once, and the distributed
# finite check uses one scalar MAX reduction. Optimizer updates and data order
# are unchanged; float64 validation accumulation preserves the prior Python
# double addition order. Bridge only these exact reviewed source pairs.
CPU_SYNC_OPTIMIZATIONS = {
    'train.py': ('e65a1a3b3b3fb9be0675769e5582d88fffbafc2a16bde061139c4503e4e9f103',
                 'e4c8159ad189c1eaed7610a3d52d2e92da6c019981e344503ef58080ff3e254d'),
    'distributed.py': ('894f8d1add8b3fc55cae7d865dbed923a40fc272efd855972c226a013ded749c',
                       '41f6bb548a9bf976dfffadeb890b3f5efaa135153fb6746bbec5656985925d0d'),
}


def before_cpu_sync_optimizations(current):
    sources = current.get('source_sha256', {})
    changed = sources.keys() & CPU_SYNC_OPTIMIZATIONS.keys()
    if 'train.py' not in changed or any(
            sources[name] != CPU_SYNC_OPTIMIZATIONS[name][1] for name in changed):
        return None
    return dict(current, source_sha256={
        **sources, **{name: CPU_SYNC_OPTIMIZATIONS[name][0] for name in changed}})


# Runtime validation sampling changes the scored view, not optimizer updates or
# data order. Legacy resumes deliberately reconstruct the old CPT prefix or full
# SFT view in train(), so remove sampling metadata and restore the exact reader pins.
VALIDATION_SAMPLING = {
    'train.py': (AUTO_VALIDATION['train.py'][1],
                 'e4c8159ad189c1eaed7610a3d52d2e92da6c019981e344503ef58080ff3e254d'),
    'validation_sampling.py': (None,
                               '9f8054058caecd87ed154ce798e412963634ee5b366007211280414d91170c7d'),
    'data_cache.py': ('cb51225b206f5460901435a7cca182c5f191cf5ec2462e56aef834f6a8d2ab22',
                      '1f027baeab25aa5fbf57a5a3eac08fdb74dd0bb00105c8876bd0505cde1ebd84'),
    'cpt.py': ('0bd9129f92d8870077131c56677b411a37382d08fd5b7a66861b1cafe19e2311',
               'f0977e31a8eb2464fddc2b46a5da7b8e67b9cdc43bf5c090ac1ce80d4251c798'),
    'cpt_tokens.py': ('5606e88793d0dfab23dd5730346a9f240154373eb31743c75e3d69cc348f6569',
                      'aa0de16a8bdc3206bde22db5cf0b258ae4aa24b58031e2139575f6fab79a831f'),
}


def before_validation_sampling(current):
    sources = current.get('source_sha256', {})
    if current.get('stage') not in ('cpt', 'sft', 'qat'):
        return None
    readers = ('cpt.py', 'cpt_tokens.py')
    required = ('train.py', 'data_cache.py', 'validation_sampling.py')
    required += readers if current.get('stage') == 'cpt' else tuple(
        name for name in readers if name in sources)
    train_hashes = {VALIDATION_SAMPLING['train.py'][1], CPU_SYNC_OPTIMIZATIONS['train.py'][0]}
    if (sources.get('train.py') not in train_hashes
            or any(sources.get(name) != VALIDATION_SAMPLING[name][1]
                   for name in required if name != 'train.py')):
        return None
    data = current.get('data')
    validation = data.get('validation') if isinstance(data, dict) else None
    if not isinstance(validation, dict) or not isinstance(validation.get('sampling'), dict):
        return None
    legacy_data = dict(data)
    legacy_validation = dict(validation)
    legacy_validation.pop('sampling', None)
    legacy_data['validation'] = legacy_validation
    legacy_sources = {name: digest for name, digest in sources.items() if name != 'validation_sampling.py'}
    legacy_sources['train.py'] = VALIDATION_SAMPLING['train.py'][0]
    legacy_sources['data_cache.py'] = VALIDATION_SAMPLING['data_cache.py'][0]
    for name in readers:
        if name in legacy_sources:
            legacy_sources[name] = VALIDATION_SAMPLING[name][0]
    return dict(current, data=legacy_data, source_sha256=legacy_sources)


# Configurable Loop width and fresh Dense PLE boundaries must not make an
# older checkpoint silently change its serialized interval or reader sites.
# These are exact reviewed source pairs, not a blanket hash ignore. Every
# other signature field (especially architecture.layers and PLE metadata)
# remains part of the comparison. The second pair covers the short-lived
# pre-review draft as well as the last dynamic-layout handoff state.
LOOP_WIDTH = {
    'train.py': ('f31b598d41f4788d83f854e030c786604e618db6f87ccf142a4ba0802c67e04b',
                 'ab6d034a4889081ccdd387b3990f300be75005447a04e8079aa35c09c3de6b96'),
    'full.py': ('67c061e60ba07a7f051b03e8e2dd73f217caa1ec967b4e8dbea21ed3bd72eedc',
                 '86005a3c1a6736bf7d061d96f59488f4fe43332b102f4c1fdb743b32cde144a2'),
    'architecture.py': ('046a316fbca80007c118464c86841ba3d4842067846e0c3a9f64113bc1b37bb4',
                 '8d10f5f5f66b0e9cebba709c3a4e5683473468f9b3011f70c26e26fc7b5d89e0'),
    'architecture_config.py': ('a0d88bc2b86ad07c0226aebb31bb0b0790aa19cdb587a8dc1791664ae43d8031',
                 '9ccb0367d0eb361436759a4e062702035a8ccbe3f51ad9f8cef08d08ca2f1232'),
    'dual_loop.py': ('dc2f6a6c680e9c5a67a16732dbc6e1172781226f086aa918ad0268c2848aab37',
                 'd8cf24e66ad8f93516f95c584534dad50b83899502030486468ec289e5830cc8'),
    'ple_config.py': ('48718c50f6a3724f54e594a3e9a435368a0d967695f083fd225ede130f73eb42',
                 '06d3a863cb0e9ee30b323096c3ad54d68bb6d0662720cff39221516f34e6dc2d'),
}
LOOP_WIDTH_DRAFT = dict(LOOP_WIDTH, **{
    'architecture_config.py': ('55091ce2070643251c9144ed3759fb0071e35408201ab951682ae1b16395d366',
                               LOOP_WIDTH['architecture_config.py'][1]),
})

# The scoped patch based on the current HEAD also includes the minimal
# Dense depth/config prerequisites. Keep a separate exact pair for that base
# so their source hashes are migrated rather than ignored.
LOOP_WIDTH_BASE = {
    'train.py': ('440d5bc019f4b8b95d28fc144033f3c4dae31ce9d8f1c6c6095775f4b1e64b48',
                 'ab6d034a4889081ccdd387b3990f300be75005447a04e8079aa35c09c3de6b96'),
    'qwen.py': ('ae19c66761bfaaf9be478269f1dc19c692d69f90563af6b550337aa595bbb9f5',
                 'e51325c170521a43c3741fa41e16fe9ad00a6786ea1752f5d32e2a35a7be2ace'),
    'full.py': ('7b41dc2e6cf61ea9cbe327356bc0179b67d0b7dcd5abde86b847cac172798d52',
                 '86005a3c1a6736bf7d061d96f59488f4fe43332b102f4c1fdb743b32cde144a2'),
    'architecture.py': ('762d8b0b1e723f21dcb6e7f937144915d9235ff03402ea812a6504c44f4dc784',
                 '8d10f5f5f66b0e9cebba709c3a4e5683473468f9b3011f70c26e26fc7b5d89e0'),
    'architecture_config.py': ('5eb7551585700a7a79fbc8aa19f3bfc6e9c8459606372d3063e54c23a79e4ee6',
                 '9ccb0367d0eb361436759a4e062702035a8ccbe3f51ad9f8cef08d08ca2f1232'),
    'dual_loop.py': ('f1d64776d8660d6915b273e2dea6f2785f80b8a94f76b545e5b09812ab55deab',
                 'd8cf24e66ad8f93516f95c584534dad50b83899502030486468ec289e5830cc8'),
    'ple.py': ('83911c92c92f2f01aa6252cc08ffcdb6558a28cf941f2f0cf8d1254bf01e4e58',
                 'fd7003febabcd433880d14ee688c58852094bad654e1753900018194aed0e3e7'),
    'ple_config.py': ('75e96d06d82601fa0344dc809c586e563b9301ab9d90eeaac60ca85c3e601068',
                 '06d3a863cb0e9ee30b323096c3ad54d68bb6d0662720cff39221516f34e6dc2d'),
    'gated_residual.py': ('34ec5374845ff8415841993dedfad5afa4c8f14e173c0932d2236028d3c24e81',
                 '2467cbf5c31af77a0470df47528a78bca01e886a4d00f52064354645ab52f75c'),
}

# Exact immediate-parent bridges for the rebase that combined Loop/PLE with
# upstream bad-batch safety. Keep the older reviewed chains above unchanged.
REBASE_LOOP_PARENT = {
    'train.py': ('ab6d034a4889081ccdd387b3990f300be75005447a04e8079aa35c09c3de6b96',
                 'a02b78d4358ff77e56c8f40c86533b9dc6565034e5be959f403bcbf7b4636da4'),
}
REBASE_UPSTREAM_PARENT = dict(LOOP_WIDTH_BASE, **{
    'train.py': ('2acd67a5dfb3b1d0710e16e6104a6c174c21230cb015a51ddfcf945076e2428a',
                 REBASE_LOOP_PARENT['train.py'][1]),
})


# With ESC disabled the existing Dense and Loop schedules and state dicts are unchanged.
ESC_OFF = {
    'train.py': ('e4c8159ad189c1eaed7610a3d52d2e92da6c019981e344503ef58080ff3e254d',
                 'ec0d1427b9f1c5f56fdbae6d87f1af0aa34ad2a8b6bf8048071bc0c1d3f99c68'),
    'full.py': ('ebf782ff2cacbfd8c1e9681a0973ee3e09c42b21452a75d5adac7add80971636',
                 '38793a7d1e941ed9e58bbbf92d6ef59600ad303519424d27e5759fa53c968148'),
    'architecture.py': ('8d10f5f5f66b0e9cebba709c3a4e5683473468f9b3011f70c26e26fc7b5d89e0',
                 'e2cac430a6053a897d614559ad62f07f246ce79258d6c888ac5ce092c398859a'),
    'architecture_config.py': ('9ccb0367d0eb361436759a4e062702035a8ccbe3f51ad9f8cef08d08ca2f1232',
                 'b17bc67e0b8c759fbe171f952472a1a6b1cc1f8b7f82f40a4a02e9d86c9a9dda'),
    'forward.py': ('495384bea3db047fe00cfffaf63ee5213931f841278f5ed3bb6a09addf21ccb6',
                 '93033f14d971c10fad6a3e97e3ba809868bb4fd46659ce5ceb1a86ab8cc88e31'),
    'dual_loop.py': ('d8cf24e66ad8f93516f95c584534dad50b83899502030486468ec289e5830cc8',
                 '926d2d0f57d15e445fd13f7341acb9f0539cfe765cb32a520f8d069af7ad5d31'),
}


# Removing the notebook packager changed only CLI registration and diagnostics.
CLI_CLEANUP = {
    'train.py': (ESC_OFF['train.py'][1],
        '50d7e9ea6786ae96458bdd807ca7a16e0d8e071e41ce196fd7978dd11e5bbf80'),
    'architecture_config.py': (ESC_OFF['architecture_config.py'][1],
        '15a392a20c068b2e514f3d0044922dad68eff7ec121f73c06295bd10ebd8070b'),
}


# Without second-visit adapters the original Loop and Dense computations are unchanged.
LOOP_LORA_OFF = {
    'train.py': (CLI_CLEANUP['train.py'][1],
        '3544f263f4fc7f54fb16e80f93289d9ffb61e1b9d8b6b0edd9222681adc2db05'),
    'full.py': (ESC_OFF['full.py'][1],
        '6dc45ebb9f5ee20b6ccd687e59ee48d7087be835bebb0dcbfa4a2f7c2db5a6c3'),
    'architecture.py': (ESC_OFF['architecture.py'][1],
        '06cc65e012e3aa339b5dd198f7c4c6040df52ab06741094e5f94eff3fd08936e'),
    'architecture_config.py': (CLI_CLEANUP['architecture_config.py'][1],
        'e713bc6ebe3ea41bca981bce6a13d997a3a40a66eb4f93e24eeaf6a558607da1'),
    'forward.py': (ESC_OFF['forward.py'][1],
        '5375656c23b6c20bf09f79ee57ab2acbafac1f0ae4234b60ba2118570b6bcba9'),
}


# The v1 layout retains its original two o_proj adapters and parameter order.
LOOP_LORA_V1 = {
    'train.py': (LOOP_LORA_OFF['train.py'][1],
        'c8afff969e38e1fa5cb3ebb517917a7a848a138f8e596d7902b0c7ba4c530628'),
    'full.py': (LOOP_LORA_OFF['full.py'][1],
        '8adad963ec57a12d4070b4ee565a8a5e81f3527c88a0cdaf4a514e1db6ce2517'),
    'architecture.py': (LOOP_LORA_OFF['architecture.py'][1],
        '803594dcfc7b223fb6cf353361b48837d02ec4d1123296de205e74f3ac681d5c'),
    'architecture_config.py': (LOOP_LORA_OFF['architecture_config.py'][1],
        '31a3ede30fea2cc791891dd97665d3a860a9c6aa3a361f3665935acbbbcd8d52'),
    'loop_lora.py': ('f610330cc0e63f916a80c75beeb765c12b54590e8c8ae30e3654b1b719bdf012',
        'c8c43472959fbdb6eef7605c51566882d442f875c22ac1b4d2e68a63ad0d84ee'),
}


# Boundary reads are opt-in. With them off, all original paths and tensor layouts are unchanged.
BLOCK_ATTNRES_OFF = {
    'train.py': (LOOP_LORA_V1['train.py'][1],
        'aa6adc35ae887c9bd9f2486ae927586fce50eaa68866ec97c334aa35ad8de804'),
    'full.py': (LOOP_LORA_V1['full.py'][1],
        '64fbc7d8d77d1e2947ecf5e60fd3b402dbbd0c780761eeb1e0928b5e65c532ed'),
    'architecture.py': (LOOP_LORA_V1['architecture.py'][1],
        '86cbff732e29a45eb21cf9fbec44545ad5235d082078bdf6f3a1e60c2ae0fbbd'),
    'architecture_config.py': (LOOP_LORA_V1['architecture_config.py'][1],
        'b92d8e4de5ea5892698c6262d66eccd6b0e89f2ad85e3aaf37588b000556f913'),
    'forward.py': (LOOP_LORA_OFF['forward.py'][1],
        '926be186d64b97e5c09cae2a0db1d4af0d44debbe2d09dadaeca8dfeef34655d'),
    'dual_loop.py': ('926d2d0f57d15e445fd13f7341acb9f0539cfe765cb32a520f8d069af7ad5d31',
        '70d76f0e586f5480c9b75589a3a010324b0c99cdecd646434e4ca5e2f380d151'),
}


# Version 1 and 2 keep shared RMSNorms. The training entry point is unchanged.
LOOP_SHARED_NORMS = {
    'loop_lora.py': (LOOP_LORA_V1['loop_lora.py'][1],
        'bb021c97946cd97d392858cc64fc729a8a9e3bc8a43324026b133511aefde224'),
    'architecture_config.py': (BLOCK_ATTNRES_OFF['architecture_config.py'][1],
        '1803c9817ab8aac79e2153c5b685a5eb56c796aa621155c7fc9a4ec6cbc0efbd'),
    'full.py': (BLOCK_ATTNRES_OFF['full.py'][1],
        'f77ec55470049295c6af83d217ce5a585a1320044b11f97fde3f1fde9f1d3cc9'),
}


# S0 is strictly opt-in. Existing runs retain the upstream zero-state GDN path.
S0_OFF = {
    'architecture.py': (BLOCK_ATTNRES_OFF['architecture.py'][1],
        '1d5914963a2f3709dc577e2c628c39dc142d8a2d2c330368dc64419f5335ac14'),
    'architecture_config.py': (LOOP_SHARED_NORMS['architecture_config.py'][1],
        'f2cda49aaf8513528bb61356bc67276daf4a20b30afd708dd66bbcfac3b0a2a8'),
    'full.py': (LOOP_SHARED_NORMS['full.py'][1],
        '9c3d6db2101a615243afe73446d12fbb804e660a899cba9b1421a527e552367f'),
    'train.py': (BLOCK_ATTNRES_OFF['train.py'][1],
        'ebb8824f6348ab6231801584f57b9ab1d710c622dd99cb0b1cbd1d5b91cb86e4'),
}


# Only fresh --restore-best initialization changed. Resume still reads the
# serialized PLE index and the saved mixed-optimizer rate selection.
BEST_PLE_RESTORE = {
    'train.py': (S0_OFF['train.py'][1],
        '3dfaf6a72dfcff0f4e5602e4c2b5d27c4f462eed8faae3f9f58a80c4f3c2d4b7'),
    'ple_config.py': (LOOP_WIDTH['ple_config.py'][1],
        '1daaa120d4f6432093b0f3a8b59bf319e57e2bcb35d0c0eb1424b12d9150bd2a'),
}


LINEAR_CE = {
    'train.py': (BEST_PLE_RESTORE['train.py'][1],
        'ece4c39166c9371e2a49c567a471372f6b97b2172b5070af516569f785279d60'),
    'mtp.py': ('b95d946d903cdaf5b65871a32ba46e17ba326f8355cacade457c05f96aee417d',
        'fdd53ad6ba372990e77f443ebc0dec64bb69efdc934a2ab77d0cee9db2261de4'),
    'mp_pipeline.py': ('5ff9bb6cb4ab4ff26fdee5bc6995378c4eb7e8c22da790d0dd96edff4e5be200',
        'b861d3d16d2f3fca131914d66cf0d910716eab7ba873db4b49717cf2b327921d'),
    'mp_dual.py': ('a0b3f874f60b6c7d6463b0d5a566d40be2adb5508ad1e797c5b04814837c1102',
        '188ad6086dc8a9659ad4613d1e08330086398ffd9dec5bdefaefcb182183808c'),
}
LINEAR_CE_SOURCES = {
    'projection.py': 'c783807cdd4e43e312339c58828f75bdd24e036cb8f4b2fd9e63994914c7b621',
    'loss_config.py': '82503c73a3134c964c4f6edfa4ef1b2c932baa6719714cc76ac70ba449e2c88c',
}

# Standard CE now enters the same supervised forward and summed-loss interface as
# chunked/fused CE. The math and token normalization are unchanged; bridge only
# the exact reviewed sources so existing checkpoints keep their reduction order.
UNIFIED_CE = {
    'train.py': ('885795f0601ddd7d0f4e392020b1cca55a356f69296836c2a1f44f711ba32428',
                 '0b2c5e3d7eb96457eec159de07bc8abc7ba60a15f732b3bd3fc3f718551cf4df'),
    'mp_pipeline.py': ('b861d3d16d2f3fca131914d66cf0d910716eab7ba873db4b49717cf2b327921d',
                       'e858d1825bba7ce44a8af087185f34fec5dc4ca4a0146a2e80af2228f7e32baa'),
    'projection.py': ('c783807cdd4e43e312339c58828f75bdd24e036cb8f4b2fd9e63994914c7b621',
                      'ddda4b1c07525a3cb0774d92c2124b1318fc986a1b5abbf68148e9155e00594a'),
}


# Only initialization changed. Device dispatch and package versions remain
# part of the checkpoint, and every new process runs the GDN validation.
GDN_WARMUP = {
    'train.py': (LINEAR_CE['train.py'][1],
        '885795f0601ddd7d0f4e392020b1cca55a356f69296836c2a1f44f711ba32428'),
}


# Variable-length wrappers are inactive for legacy fixed batches. Bridge only
# the exact reviewed sources when no token-batching policy was recorded, then
# reuse the older CE/validation migrations above for pre-packing checkpoints.
VARIABLE_LENGTH_LEGACY = {
    'train.py': ('0b2c5e3d7eb96457eec159de07bc8abc7ba60a15f732b3bd3fc3f718551cf4df',
                 '3935ecbc91bc81104a3635ae0667ddb7be833e4d4dac573a2f1fbb63f09057cc'),
    'qwen.py': ('8196f291d193410ac8ac6bcb09be2dda105662b0ef11994b89495462e1ca74d9',
                '219722b7dd238310b916839e20b039f77df933d9115be3467035dad9d13b6036'),
    'projection.py': ('ddda4b1c07525a3cb0774d92c2124b1318fc986a1b5abbf68148e9155e00594a',
                      '363bd5f5878e047c4c23432f022cde0b1187f7a46012b3361712c1e6b9a05597'),
    'full.py': ('9c3d6db2101a615243afe73446d12fbb804e660a899cba9b1421a527e552367f',
                '212345fd29f75ac3400b5c046fd25a566933c5e369ec975d3671ad8c3a7997bd'),
    'forward.py': ('926be186d64b97e5c09cae2a0db1d4af0d44debbe2d09dadaeca8dfeef34655d',
                   '4c2bd6a82af5b0ccef8eea8b133d0915c12fee85b3050afd2c77266e3c40b58a'),
    'mtp.py': ('fdd53ad6ba372990e77f443ebc0dec64bb69efdc934a2ab77d0cee9db2261de4',
               '6f26156e6d5fb7657953081b17bd34e91e4c8cac88b3cd5b25b10b6724d515ef'),
    'distributed.py': ('41f6bb548a9bf976dfffadeb890b3f5efaa135153fb6746bbec5656985925d0d',
                       '91266c10453767910d603c88729621f79666af8757376c5ddcf1543d5ea3f4f1'),
}


def before_variable_length(current, previous=None):
    sources = current.get('source_sha256', {})
    if ('batching' in current or 'packed_execution' in current or 'varlen.py' in sources):
        return None
    changed = sources.keys() & VARIABLE_LENGTH_LEGACY.keys()
    if 'train.py' not in changed or any(
            sources[name] != VARIABLE_LENGTH_LEGACY[name][1] for name in changed):
        return None
    prior_sources = dict(sources)
    previous_sources = (previous or {}).get('source_sha256', {})
    for name in changed:
        # Some transitional checkpoints already contain an unchanged packing
        # source (for example qwen.py). Preserve that exact reviewed hash while
        # migrating the sources that actually differ from the older checkpoint.
        if previous_sources.get(name) != sources[name]:
            prior_sources[name] = VARIABLE_LENGTH_LEGACY[name][0]
    # The canonical pre-packing trainer predates the optional multi-dataset
    # sampler. Restore its matching sampler before the older validation bridge
    # checks the full SFT split for a checkpoint without sampling metadata.
    sampler = 'validation_sampling.py'
    if (current.get('stage') == 'sft' and 'validation' not in current
            and prior_sources['train.py'] == VARIABLE_LENGTH_LEGACY['train.py'][0]
            and sources.get(sampler) == MULTI_DATASET_VALIDATION[sampler][1]
            and sampler not in previous_sources and previous is not None):
        prior_sources[sampler] = MULTI_DATASET_VALIDATION[sampler][0]
    if prior_sources == sources:
        return None
    return dict(current, source_sha256=prior_sources)


# Scalable packing preserves the legacy BFD order and metrics while changing
# the backing containers. Bridge only the exact reviewed sources; plan_storage.py
# is a new dependency and was absent from every pre-integration signature.
SCALABLE_PACKING = {
    'variable.py': ('60ebd0d8cef8427d994c9c0425b60644a7badb98c670c8dde0f094be4792940d',
                    '8f5a8db00aefc2c4f555cf2105bf6edeb69c4f75a1c6863161cfc4d04dbe3f2a'),
    'token_batching.py': ('ab64e3d86a52f25546e628acc18022eb006cb5adf4e3a9959c272784f47cd772',
                          '932549b7add76ea51de1e0ffad37a78d71d76d96070b073b4ae96fb7c1a9598d'),
}
PLAN_STORAGE_SHA256 = '8ebaba4acdd0f532a1cde2da2e5c9be30e2aa7290f2ecf8ed996397c60994722'
TRAINER_SIGNATURE_INTEGRATION = (
    '47c6ef0046a4890b156b3934448388b15f333fc6df8e265a8ec1cbd292c155ac',
    '7c9265e0f5a6803f1109e4abe78fa0ea59695a570cb454e5ee4bd8516f3318eb',
)


def _plan_storage_pin_matches(current):
    sources = current.get('source_sha256', {})
    validation = current.get('validation') or {}
    config = validation.get('config') or {}
    needs_pin = 'batching' in current or 'packed_execution' in current or config.get('padding_free')
    return not needs_pin or sources.get('plan_storage.py') == PLAN_STORAGE_SHA256


def before_scalable_packing(current):
    sources = current.get('source_sha256', {})
    if (current.get('stage') not in ('cpt', 'sft', 'qat')
            or not ('batching' in current or 'packed_execution' in current or 'variable.py' in sources)
            or not _plan_storage_pin_matches(current)):
        return None
    changed = sources.keys() & SCALABLE_PACKING.keys()
    if not changed or any(sources[name] != SCALABLE_PACKING[name][1] for name in changed):
        return None
    prior_sources = {**sources, **{name: SCALABLE_PACKING[name][0] for name in changed}}
    prior_sources.pop('plan_storage.py', None)
    return dict(current, source_sha256=prior_sources)


def before_plan_storage_signature(current):
    """Allow main@0eb7342 packed checkpoints that predate the new source pin."""
    sources = current.get('source_sha256', {})
    if (current.get('stage') not in ('cpt', 'sft', 'qat')
            or sources.get('plan_storage.py') != PLAN_STORAGE_SHA256
            or sources.get('variable.py') != SCALABLE_PACKING['variable.py'][1]):
        return None
    prior_sources = dict(sources)
    prior_sources.pop('plan_storage.py')
    return dict(current, source_sha256=prior_sources)


def _before_source_change(current, pairs, *, anchor='train.py'):
    sources = current.get('source_sha256', {})
    changed = sources.keys() & pairs.keys()
    if anchor not in changed or any(sources[name] != pairs[name][1] for name in changed):
        return None
    return dict(current, source_sha256={**sources, **{name: pairs[name][0] for name in changed}})


def before_loop_width(current):
    return _before_source_change(current, LOOP_WIDTH)


def before_loop_width_draft(current):
    return _before_source_change(current, LOOP_WIDTH_DRAFT)


def before_loop_width_base(current):
    return _before_source_change(current, LOOP_WIDTH_BASE)


def before_rebase_loop_parent(current):
    return _before_source_change(current, REBASE_LOOP_PARENT)


def before_rebase_upstream_parent(current):
    return _before_source_change(current, REBASE_UPSTREAM_PARENT)


# The opt-in multi-dataset validation engine does not alter legacy optimizer
# updates or data order. Bridge only the exact reviewed trainer/sampler pair;
# checkpoints that actually used validation.config must match exactly.
MULTI_DATASET_VALIDATION = {
    'train.py': ('3935ecbc91bc81104a3635ae0667ddb7be833e4d4dac573a2f1fbb63f09057cc',
                 '7c9265e0f5a6803f1109e4abe78fa0ea59695a570cb454e5ee4bd8516f3318eb'),
    'validation_sampling.py': ('9f8054058caecd87ed154ce798e412963634ee5b366007211280414d91170c7d',
                               '4ad7133a684ae561ab86a6defc3538f8c5a9fdb2acb2c717b6fff6b8afa9ab1d'),
}


def before_multi_dataset_validation(current):
    sources = current.get('source_sha256', {})
    if ('validation' in current or current.get('stage') not in ('cpt', 'sft', 'qat')
            or any(sources.get(name) != pair[1] for name, pair in MULTI_DATASET_VALIDATION.items())):
        return None
    return dict(current, source_sha256={
        **sources, **{name: pair[0] for name, pair in MULTI_DATASET_VALIDATION.items()}})


def before_trainer_signature_integration(current, previous=None):
    """Bridge only the reviewed trainer/signature construction transition.

    Validation modules and the effective validation configuration stay exact. The
    trainer hash changed when plan_storage.py was added to the signature, and the
    shared packing sources may be either side of the scalable-packing merge.
    """
    sources = current.get('source_sha256', {})
    old_train, new_train = TRAINER_SIGNATURE_INTEGRATION
    if (current.get('stage') not in ('cpt', 'sft', 'qat')
            or sources.get('train.py') != new_train
            or not _plan_storage_pin_matches(current)):
        return None
    previous_sources = (previous or {}).get('source_sha256', {})
    prior_sources = dict(sources)
    prior_sources['train.py'] = old_train
    for name, pair in SCALABLE_PACKING.items():
        if name not in sources:
            continue
        if sources[name] != pair[1]:
            return None
        if previous_sources.get(name) != sources[name]:
            prior_sources[name] = pair[0]
    prior_sources.pop('plan_storage.py', None)
    return dict(current, source_sha256=prior_sources)


# The validation branch predates variable-length packing. Preserve exact legacy
# checkpoints from that merge parent as well as the main-lineage bridge above.
# Validation-enabled checkpoints remain strict: their execution code changed.
MULTI_DATASET_VALIDATION_PRE_MERGE = {
    'train.py': ('84292637ac6f9184b076b02f72437917b4f37ccee28754a2074e272cb9189556',
                 '7c9265e0f5a6803f1109e4abe78fa0ea59695a570cb454e5ee4bd8516f3318eb'),
    'projection.py': ('3e6843ef80b11ab197c701aaf47470b79b0863f74312bb5e8f29acb967713570',
                      '363bd5f5878e047c4c23432f022cde0b1187f7a46012b3361712c1e6b9a05597'),
    'qwen.py': ('8196f291d193410ac8ac6bcb09be2dda105662b0ef11994b89495462e1ca74d9',
                '219722b7dd238310b916839e20b039f77df933d9115be3467035dad9d13b6036'),
    'full.py': ('9c3d6db2101a615243afe73446d12fbb804e660a899cba9b1421a527e552367f',
                '212345fd29f75ac3400b5c046fd25a566933c5e369ec975d3671ad8c3a7997bd'),
    'forward.py': ('926be186d64b97e5c09cae2a0db1d4af0d44debbe2d09dadaeca8dfeef34655d',
                   '4c2bd6a82af5b0ccef8eea8b133d0915c12fee85b3050afd2c77266e3c40b58a'),
    'mtp.py': ('fdd53ad6ba372990e77f443ebc0dec64bb69efdc934a2ab77d0cee9db2261de4',
               '6f26156e6d5fb7657953081b17bd34e91e4c8cac88b3cd5b25b10b6724d515ef'),
    'distributed.py': ('41f6bb548a9bf976dfffadeb890b3f5efaa135153fb6746bbec5656985925d0d',
                       '91266c10453767910d603c88729621f79666af8757376c5ddcf1543d5ea3f4f1'),
    'mp_pipeline.py': ('b861d3d16d2f3fca131914d66cf0d910716eab7ba873db4b49717cf2b327921d',
                       'e858d1825bba7ce44a8af087185f34fec5dc4ca4a0146a2e80af2228f7e32baa'),
}


def before_multi_dataset_validation_pre_merge(current):
    sources = current.get('source_sha256', {})
    required = {'train.py', 'projection.py', 'qwen.py', 'full.py', 'forward.py'}
    if ('validation' in current or 'batching' in current or 'packed_execution' in current
            or 'varlen.py' in sources or current.get('stage') not in ('cpt', 'sft', 'qat')
            or not required <= sources.keys()):
        return None
    changed = sources.keys() & MULTI_DATASET_VALIDATION_PRE_MERGE.keys()
    if any(sources[name] != MULTI_DATASET_VALIDATION_PRE_MERGE[name][1] for name in changed):
        return None
    return dict(current, source_sha256={
        **sources, **{name: MULTI_DATASET_VALIDATION_PRE_MERGE[name][0] for name in changed}})


# Only the reviewed synchronous-equivalent read order and inactive adapters
# may bridge. Never rewrite backend selections, batching, sampler or data.
INTEGRATED_EXECUTION = {
    'train.py': 'e1c676f8742eb6334824be50422b949bb857389b7833e5de95b850763a465691',
    'update_stream.py': '7619cb6ff6dbdd438b410a74624ef3a814c14d1b884f3fe5bf7ccc14e1d9d3f2',
    'prefetch.py': 'ef8f6cc25eec86d76e553387371c80d6f983339ab98954b96df4fd39ebfa306f',
    'plan_storage.py': '8ebaba4acdd0f532a1cde2da2e5c9be30e2aa7290f2ecf8ed996397c60994722',
    'variable.py': '8f5a8db00aefc2c4f555cf2105bf6edeb69c4f75a1c6863161cfc4d04dbe3f2a',
    'token_batching.py': '932549b7add76ea51de1e0ffad37a78d71d76d96070b073b4ae96fb7c1a9598d',
    'execution.py': 'be825fc8dbe4fe328f730b6973d7d34d8fd778f37750b59ecdaf7e5906d3698b',
    'varlen.py': '33a00567d0c14beab6fcf36a4cdb7f9a599a8a2d01f16220f2e7bdd16e26d76c',
    'varlen_gdn.py': '1cc04e5f3e58ae9a904df642ea0e40bb25bb58dbe05f43313cb94929511e3be0',
    'varlen_attention.py': '459bada95c61b68b82677dfd0566be1392fa29a8a6ba99240093dd2e87219ca2',
}
PRE_EXECUTION = {
    'train.py': MULTI_DATASET_VALIDATION['train.py'][1],
    'varlen.py': '2fa8abdb5d605bcbca9d900a0ba799e5b20fec3a92ca2861a38f25bc8c0790a4',
}


# Only the synthetic convolution probe changed. Preserve the recorded
# execution backend, training math, data and every other source pin.
PACKED_CONV_PROBE = {
    'varlen_gdn.py': (INTEGRATED_EXECUTION['varlen_gdn.py'],
                      '3ca278d72d6a55fb32a499fe041e27803f98e7ef58e27ca46bbc7beab33bbf1f'),
}


# Exact transition from the monolithic trainer to training/engine. Every
# extracted file is required, even for a resume from a much older checkpoint.
ENGINE_SPLIT = {
    'train.py': 'e50bcb6e7f40205b17272b6f9861e94a5fbb6b073041e0fe4c6c0d4f9cb84cba',
    'rl.py': '8fa88a29258b9869d1937200c0213cd036134ff81fb3e9b0584f774e0fee5a74',
    'engine/__init__.py': '4c540e9937faeb58404a3e76881b17e3a7078eb377df0c5454daf6678b971c40',
    'engine/checkpoints.py': '7fbee7dee7d1b8fbaafafbb715f422fa8a6405cc98e129e3c0eaad0429bab49a',
    'engine/devices.py': 'c9825ee059dc8c9a70e34cb5ac21adbe33259a7b18e8ab7f3868bb73c637d446',
    'engine/examples.py': '371fa21e742daeea2d32fb40249dcecd3b3da291280a45d4d139c57a16debe3e',
    'engine/options.py': '8c2530a4a32e6b86a21752311a9adcc49c13649a95d03afd81dfb624790c7ce2',
    'engine/policy.py': 'a329f73da3bf531316e0f38489c84e5a32beaf27e3b1208fdb59628f514af0f1',
    'engine/signature.py': '6c010546b9fe3fc19af7d8155226b66845a2f7200da78637e0a0b93d988bfd28',
}


COMPILE_EXECUTION = {
    'execution.py': (INTEGRATED_EXECUTION['execution.py'],
                     '027dd92439adb5e04c72bd52f7803ff37cae8c036f0bb1ab41f6a19058f445fb'),
}

# Old padded checkpoints retain the padded BFD order. Only a fresh bucket
# run records grouping=length-v1, which has no earlier source equivalent.
LENGTH_BUCKETS = {
    'engine/policy.py': (ENGINE_SPLIT['engine/policy.py'],
                         'f68119ea688fad51b8274334ff80347a23cdf7eacbad4dbf5aba965f5a7ab31b'),
    'token_batching.py': (INTEGRATED_EXECUTION['token_batching.py'],
                          '60ba1a91db68b7621aaacbe0937437acb3bf381010b523e7a87376a779de8e14'),
}


# Physical-budget padded BFD is a new opt-in grouping identity. Existing
# fixed, packed, bucket and legacy padded checkpoints retain their old math
# and exact grouping; never migrate a new physical-bfd-v1 record backwards.
PHYSICAL_PADDED_BFD = {
    'engine/policy.py': (LENGTH_BUCKETS['engine/policy.py'][1],
                         'd161e569dc999a8c42f79419766c003a26cfd3d5739491bde957db70026b68f0'),
    'token_batching.py': (LENGTH_BUCKETS['token_batching.py'][1],
                          '6fcab2c3afcf8d02a228ba3370a158a8cabcfad036e5a2b9e12f7ca56e07eb73'),
}


def before_physical_padded_bfd(current):
    if (current.get('batching') or {}).get('grouping') == 'physical-bfd-v1':
        return None
    if 'batching' in current and current.get('source_sha256', {}).get('token_batching.py') != PHYSICAL_PADDED_BFD['token_batching.py'][1]:
        return None
    return _before_source_change(current, PHYSICAL_PADDED_BFD, anchor='engine/policy.py')


def before_engine_split(current):
    stage = current.get('stage')
    sources = current.get('source_sha256', {})
    if stage not in ('sft', 'cpt', 'rl', 'qat'):
        return None
    expected = ENGINE_SPLIT.keys() - (set() if stage == 'rl' else {'rl.py'})
    if any(sources.get(k) != ENGINE_SPLIT[k] for k in expected):
        return None
    if any(k.startswith('engine/') and k not in expected for k in sources):
        return None
    prior = {k: v for k, v in sources.items() if k not in expected}
    prior['train.py'] = INTEGRATED_EXECUTION['train.py']
    if stage == 'rl':
        prior['rl.py'] = '012bc554cf0775d4ea67041230fd604454bba253cbcd32df351e29cd2a66ff70'
    return dict(current, source_sha256=prior)


def before_execution(previous, current):
    src = current.get('source_sha256', {})
    old = previous.get('source_sha256', {})
    if (current.get('stage') not in ('cpt', 'sft', 'qat', 'rl')
            or src.get('train.py') != INTEGRATED_EXECUTION['train.py']
            or old.get('train.py') in (None, src['train.py'])):
        return None
    required = {'train.py'}
    if current.get('stage') != 'rl':
        required.update(('prefetch.py', 'update_stream.py'))
    if 'batching' in current:
        required.update(('variable.py', 'token_batching.py', 'plan_storage.py'))
    if 'packed_execution' in current:
        packed = current['packed_execution']
        if (packed.get('full_attention') != 'segmented-sdpa'
                or packed.get('gated_delta_net') != 'segmented-stock-forward'):
            return None
        required.update(('variable.py', 'plan_storage.py', 'varlen.py', 'execution.py', 'varlen_gdn.py', 'varlen_attention.py'))
    if any(src.get(name) != INTEGRATED_EXECUTION[name] for name in required):
        return None
    prior = dict(src)
    for name in required:
        if name in PRE_EXECUTION:
            prior[name] = PRE_EXECUTION[name]
        elif name not in ('variable.py', 'token_batching.py', 'plan_storage.py') and name not in old:
            del prior[name]
    return dict(current, source_sha256=prior)


# Keep historical execution fingerprints intact. A migration removes only
# the exact helpers introduced with the new placement and memory policies.
NWAY_MP = {
    'train.py': ('e50bcb6e7f40205b17272b6f9861e94a5fbb6b073041e0fe4c6c0d4f9cb84cba',
                 '5fc5e771d7ce8e97822b564f5bf6becb367cd198960ee9c197a73ed0229e029f'),
    'full.py': ('212345fd29f75ac3400b5c046fd25a566933c5e369ec975d3671ad8c3a7997bd',
                '5dc2b967d9625a59fd198a241540c5ca4862fc182edb40ded5982adf2eaba133'),
    'precision.py': ('503d6c3bcef0bbd8ad1f531d64a76d5abb4303b8a83ccc652172170def344c33',
                     '8c3d9e11a93deb1ecc3aa5ee40d8d622b03eda41c83ed95737f62970db5eed03'),
    'distributed.py': ('91266c10453767910d603c88729621f79666af8757376c5ddcf1543d5ea3f4f1',
                       '0cb7b51085fff65d9e037f73a3268db9d6d6dd280f4ee70481d8d36eb018e7fc'),
    'execution.py': ('027dd92439adb5e04c72bd52f7803ff37cae8c036f0bb1ab41f6a19058f445fb',
                     'ac736c7486625edde2d965a68b4464642d555f3c50f5c833cf649ef6f81f8db6'),
    'mp_pipeline.py': ('e858d1825bba7ce44a8af087185f34fec5dc4ca4a0146a2e80af2228f7e32baa',
                       'dd032a69955975f0aaf4e4f5faf41cadd31343b6b2ea5628b9f8c92042a3676b'),
    'mp_dual.py': ('188ad6086dc8a9659ad4613d1e08330086398ffd9dec5bdefaefcb182183808c',
                   '3207ef1ebf31275f563612d5601f815eeb8c8f0828df2603095d25126a233e1e'),
    'engine/devices.py': ('c9825ee059dc8c9a70e34cb5ac21adbe33259a7b18e8ab7f3868bb73c637d446',
                          '71a2adcfe06e7e4ae27f3f87b488e752cc2cbc2d5544a5856301186d32cc5d81'),
    'engine/signature.py': ('6c010546b9fe3fc19af7d8155226b66845a2f7200da78637e0a0b93d988bfd28',
                            'f4bc03e50c3d1a6946337ebdaff67bbbe284bf4ec330e8ff8cd0759afcedf948'),
}
NWAY_HELPERS = {
    'activations.py': 'd7b57d509bd41eceb81c7c967ecc4649d4c328d7df40b7e03504c0c8c575d62b',
    'mp_layout.py': '6ab36e49e29ff84fd9d85fd0f0a331cd6fb8f613f5256bf903376af388bb342d',
}


FSDP_POLICIES = {
    'engine/signature.py': ('f4bc03e50c3d1a6946337ebdaff67bbbe284bf4ec330e8ff8cd0759afcedf948',
                            'b547eaf83d312a423c2cb4f8de4a2f26ed0b202a1472e4d9dfd586d4644ac116'),
    'execution.py': ('ac736c7486625edde2d965a68b4464642d555f3c50f5c833cf649ef6f81f8db6',
                     '9ac510bd1e9e7228b97b4a33e335a2e88ec5c752c9a6ef6e2e070e2806ec76e2'),
    'distributed.py': ('0cb7b51085fff65d9e037f73a3268db9d6d6dd280f4ee70481d8d36eb018e7fc',
                       '0e1557175fb85b0c302c82aace2462db7c3ece0b3f7699c9569891b066b117b7'),
    'fsdp2.py': ('9ef544db0881e0a82f374b2119a8fb2c6f343207841c2554f391925d0ecf8a18',
                 '650dc4ddad02bc9a5569c6f93b9be4887d40e5487a1ad9837134d3abd54da362'),
}


LASTKV_OFF = {
    'train.py': ('5fc5e771d7ce8e97822b564f5bf6becb367cd198960ee9c197a73ed0229e029f',
                 '57a8c989cc438ce73ed020f1db268caec912ab566940462304bab8ef901b50b8'),
    'full.py': ('5dc2b967d9625a59fd198a241540c5ca4862fc182edb40ded5982adf2eaba133',
                '625f8e3904b91a1f5919de5bb12759d3583095474ccbd73f95fb6451897c8521'),
    'engine/options.py': ('8c2530a4a32e6b86a21752311a9adcc49c13649a95d03afd81dfb624790c7ce2',
                          '97d63433a8a4442ef3e2c2e80e4686b1d18e182a1a6b1430635571e909d4f032'),
    'engine/signature.py': ('b547eaf83d312a423c2cb4f8de4a2f26ed0b202a1472e4d9dfd586d4644ac116',
                            'fd7a94dfb327a9361cde70cb26ef65f94bbba4bc93c77c4fa3fbe511953130c4'),
    'mp_pipeline.py': ('dd032a69955975f0aaf4e4f5faf41cadd31343b6b2ea5628b9f8c92042a3676b',
                       'a45d592118acd8bfc251191f88f80e7098204fd3927b3fae6fb3bdc8ea69dc21'),
    'fsdp2.py': ('650dc4ddad02bc9a5569c6f93b9be4887d40e5487a1ad9837134d3abd54da362',
                 '1a49e4e44c3e334a86c0e89b80bb20c9c0a9cb41752d7dafaeac291ba34281de'),
    'execution.py': ('9ac510bd1e9e7228b97b4a33e335a2e88ec5c752c9a6ef6e2e070e2806ec76e2',
                     '1b96f54ad97ace8c73698259b27f5a95f5a2ef95cc4a2f753d7a19405f027396'),
    'validation/benchmark.py': ('a6cb26dd2f93009ca45938fa7e14b076a0bb61f0c132e3601dd15303034c74b8',
                                '385f5a81c63a54d42757db4cc6912428a31e96e88830bd1034ecc2fa062a694b'),
    'architecture.py': ('1d5914963a2f3709dc577e2c628c39dc142d8a2d2c330368dc64419f5335ac14',
                        '0470730238984af84f5e3e6ffd1c9bfa752729b302956c67ada48dd06763e2a1'),
    'architecture_config.py': ('f2cda49aaf8513528bb61356bc67276daf4a20b30afd708dd66bbcfac3b0a2a8',
                               'bf561a13852190da502f5cd8e0ed2ddcf0affd31e3f73a0a01840f2f818c18e1'),
    'forward.py': ('4c2bd6a82af5b0ccef8eea8b133d0915c12fee85b3050afd2c77266e3c40b58a',
                   '3bf0573a913c8b57f71f5cbab810a6ca45bffb1bc601e9a9d7206e0878cb07e2'),
}


CPT_EXECUTION = {
    'train.py': ('57a8c989cc438ce73ed020f1db268caec912ab566940462304bab8ef901b50b8',
                 '1aee51373c5ac591ac0c1d813086dfd9ab577687d943624a3b74cc74a3be8c58'),
    'engine/devices.py': ('71a2adcfe06e7e4ae27f3f87b488e752cc2cbc2d5544a5856301186d32cc5d81',
                          'f12226d30b0ae8bf5b8fbca631c3fd7e53e3e0fb817c680d50ce591258aaf63d'),
    'engine/options.py': ('97d63433a8a4442ef3e2c2e80e4686b1d18e182a1a6b1430635571e909d4f032',
                          '23d7edd8a5e29e0fed1bd4a5725669e62499372ed9f9b229e8986d29ac5c1e14'),
    'engine/signature.py': ('fd7a94dfb327a9361cde70cb26ef65f94bbba4bc93c77c4fa3fbe511953130c4',
                            'eb12e71911a63384e07a2aec37c53f0704f16cf3bdf6646c08bfa1fc5a9bbcd2'),
    'engine/checkpoints.py': ('7fbee7dee7d1b8fbaafafbb715f422fa8a6405cc98e129e3c0eaad0429bab49a',
                              '4ebfa2480ec123edb91f43386f5bdfc2f8e614562bf56cb69034abc3ffc87b41'),
    'distributed.py': ('0e1557175fb85b0c302c82aace2462db7c3ece0b3f7699c9569891b066b117b7',
                       'b49dd640036dd78fab8329c71263bc300726ea2e605a8b0ffb17b42ea30382b8'),
    'fsdp2.py': ('1a49e4e44c3e334a86c0e89b80bb20c9c0a9cb41752d7dafaeac291ba34281de',
                 '8a8dcafacd70ca18d05bbe1fa5be23b1c13397a477f24ada896d69e470389f8b'),
    'execution.py': ('1b96f54ad97ace8c73698259b27f5a95f5a2ef95cc4a2f753d7a19405f027396',
                     '2e6d25594d71286568d2f93e295016076ecdfd023d56dbe5625a2bdddc418d5b'),
    'activations.py': ('d7b57d509bd41eceb81c7c967ecc4649d4c328d7df40b7e03504c0c8c575d62b',
                       'ab373322c3fb0e6bf9f0b3fa4b91e6f985e7f8546cd0a5e50b92c46c0556adbb'),
    'update_stream.py': ('7619cb6ff6dbdd438b410a74624ef3a814c14d1b884f3fe5bf7ccc14e1d9d3f2',
                         '697e926331d0100ca65dc19fa3739a1e1b87c4400bbd1a5eff34550ac99c1c58'),
    'projection.py': ('363bd5f5878e047c4c23432f022cde0b1187f7a46012b3361712c1e6b9a05597',
                      '8bcf44297e278ae0da480676e085f1305c85a1d76053813af7f8d78490ad4a41'),
    'loss_config.py': ('82503c73a3134c964c4f6edfa4ef1b2c932baa6719714cc76ac70ba449e2c88c',
                       'f9f52024412510041f381b6abb833f21e1b581a37f329e9e88d141275db333ca'),
}


def before_cpt_execution(current):
    """Undo this release only for the reviewed legacy execution paths."""
    if current.get('stage') not in ('cpt', 'sft', 'qat', 'rl'):
        return None
    sources = current.get('source_sha256', {})
    if (current.keys() & {'decoder_kernels', 'float8', 'context_parallel', 'ddp_batched_grad_copy'}
            or current.get('distribution') == 'cp'
            or (current.get('linear_ce') or {}).get('backend') in ('streamed', 'cut')
            or sources.keys() & {'efficient_ce.py', 'kernels.py', 'float8_training.py',
                                'context_parallel.py', 'cp_layers.py'}):
        return None
    required = {'train.py', 'engine/options.py', 'engine/devices.py', 'engine/signature.py'}
    if current.get('stage') != 'rl':
        required.add('activations.py')
    if current.get('distribution') in ('ddp', 'fsdp2'):
        required.add('distributed.py')
    if current.get('distribution') == 'fsdp2':
        required.add('fsdp2.py')
    if 'packed_execution' in current:
        required.add('execution.py')
    if not required <= sources.keys():
        return None
    return _before_source_change(current, CPT_EXECUTION)


# Validation checkpoint consistency only changes publication/recovery. It
# does not change the model, optimizer, data order or validation scoring.
CHECKPOINT_CONSISTENCY = {
    'train.py': (CPT_EXECUTION['train.py'][1],
                 'f14f496f393b4678cd59241e881c15d06cfb48349eac6438b0e8e233fdb0aa61'),
    'engine/checkpoints.py': (CPT_EXECUTION['engine/checkpoints.py'][1],
                              '49431aca34240091c2036be25a6144e95943ddeb42ba0b9d46f9f89f8178293b'),
    'engine/options.py': (CPT_EXECUTION['engine/options.py'][1],
                          'e376810b261513e5ddc3a0abf0b9f054a40ce535824bbcd8a1e4d66d0ee84701'),
}


def before_checkpoint_consistency(current):
    if current.get('stage') not in ('cpt', 'sft', 'qat', 'rl'):
        return None
    if not CHECKPOINT_CONSISTENCY.keys() <= current.get('source_sha256', {}).keys():
        return None
    return _before_source_change(current, CHECKPOINT_CONSISTENCY)


def before_lastkv(current):
    """Only unchanged non-LastKV runs have a predecessor before chunked attention."""
    sources = current.get('source_sha256', {})
    if (current.get('stage') not in ('cpt', 'sft', 'qat', 'rl')
            or 'lastkv_chunk_size' in (current.get('architecture') or {})
            or 'lastkv.py' in sources):
        return None
    required = {'train.py', 'engine/signature.py', 'engine/options.py'}
    if 'architecture' in current:
        required.update(('architecture.py', 'architecture_config.py', 'forward.py', 'full.py'))
    if current.get('distribution') == 'fsdp2':
        required.add('fsdp2.py')
    if 'packed_execution' in current:
        required.add('execution.py')
    if 'validation' in current:
        required.add('validation/benchmark.py')
    if current.get('mp_pipeline'):
        required.add('mp_pipeline.py')
    if not required <= sources.keys():
        return None
    return _before_source_change(current, LASTKV_OFF)


def before_fsdp_policies(current):
    """Only the unchanged default FSDP2 policy can predate policy selection."""
    sources = current.get('source_sha256', {})
    if ('fsdp_policy' in current or current.get('stage') not in ('cpt', 'sft', 'qat', 'rl')
            or sources.get('train.py') != NWAY_MP['train.py'][1]):
        return None
    if current.get('distribution') in ('ddp', 'fsdp2') and 'distributed.py' not in sources:
        return None
    if current.get('distribution') == 'fsdp2' and 'fsdp2.py' not in sources:
        return None
    if 'packed_execution' in current and 'execution.py' not in sources:
        return None
    return _before_source_change(current, FSDP_POLICIES, anchor='engine/signature.py')


def before_nway_mp(current):
    from .mp_layout import LEGACY, VERSION

    if current.get('placement') == VERSION or current.get('stage') not in ('cpt', 'sft', 'qat', 'rl'):
        return None
    old = _before_source_change(current, NWAY_MP)
    if old is None:
        return None
    sources = old['source_sha256']
    if any(sources.get(name) != ENGINE_SPLIT[name] for name in ('engine/signature.py', 'engine/devices.py')):
        return None
    helpers = set() if current['stage'] == 'rl' else {'activations.py'}
    if current.get('placement') == LEGACY and current['stage'] != 'rl':
        helpers.add('mp_layout.py')
    if sources.keys() & NWAY_HELPERS.keys() != helpers:
        return None
    for name in helpers:
        if sources.pop(name) != NWAY_HELPERS[name]:
            return None
    return old


# The original single-answer-at-a-time RLOO sampler and exact reward remain
# the defaults. Only that policy has a predecessor without rl_rewards.py.
RL_ROLLOUT = {
    'rl.py': '6009456a5250dbc22bb360724c9b64977594e342729141def6f370a5d4193c37',
    'rl_rewards.py': '3fec27d59627b8bc975630d77591808510adb18b993ee558800621382ee84394',
}


def before_rl_rollout(current):
    if (current.get('stage') != 'rl' or current.get('objective') != 'rloo-exact-v1'
            or 'verifier' in current or 'rollout_batch_size' in current):
        return None
    sources = current.get('source_sha256', {})
    if any(sources.get(key) != value for key, value in RL_ROLLOUT.items()):
        return None
    prior = dict(sources)
    del prior['rl_rewards.py']
    prior['rl.py'] = ENGINE_SPLIT['rl.py']
    return dict(current, source_sha256=prior)


# The full-graph MP path now uses one owning stream per device. It retains
# the decoder/projection, global token denominator, lookahead, backward and
# optimizer order. Staged MP only imports this helper; its math is unchanged.
# Bridge the exact source pair, without changing any other signature field.
MP_STREAM_OWNERSHIP = {
    'mp_pipeline.py': ('a45d592118acd8bfc251191f88f80e7098204fd3927b3fae6fb3bdc8ea69dc21',
                       '7ceaf2200c7aac7daaac47048aaa508c47df030a27859efccba8691a61a25cd0'),
}


def before_mp_stream_ownership(current):
    if (current.get('stage') not in ('cpt', 'sft')
            or current.get('mp_pipeline') not in ('two-slot-decoder-shared-head-v1', 'lastkv-two-slot-v1',
                                                  'dualloop-two-slot-stage-v1', 'multi-stage-tied-head-v1')):
        return None
    return _before_source_change(current, MP_STREAM_OWNERSHIP, anchor='mp_pipeline.py')


# Auto Liger tiling is a new explicit CE policy. The other backends and
# older fused checkpoints (the omitted constant means the original class)
# retain their execution order. Bridge only these two audited source digests.
LIGER_WORKSPACE = {
    'projection.py': ('8bcf44297e278ae0da480676e085f1305c85a1d76053813af7f8d78490ad4a41',
                      '2561c62c5ce63e57a232ec44c6462bb534408224c4ea6200692933ac586f53b8'),
    'loss_config.py': ('f9f52024412510041f381b6abb833f21e1b581a37f329e9e88d141275db333ca',
                       '0404b56af54966146f4ea4baec496479cf93098500e94dac253438ee1e451a7a'),
}


def before_liger_workspace(current):
    if 'chunk_mem_const' in (current.get('linear_ce') or {}):
        return None
    if not LIGER_WORKSPACE.keys() <= current.get('source_sha256', {}).keys():
        return None
    return _before_source_change(current, LIGER_WORKSPACE, anchor='projection.py')


# Shared MTP Streamed and deferred Liger are new, explicitly pinned CE
# policies. A checkpoint without these fields continues the original
# numerical path. Bridge only exact reviewed unchanged-policy source pairs.
SHARED_CE = {
    'projection.py': ('2561c62c5ce63e57a232ec44c6462bb534408224c4ea6200692933ac586f53b8',
                       '5d72b4b7f4f025895f1209e56f97d18be01e6378c26e7cd65f93ec7ab04d73a8'),
    'loss_config.py': ('0404b56af54966146f4ea4baec496479cf93098500e94dac253438ee1e451a7a',
                        '2aad82445a94fa57614bf0e07a2a272d106accf8ee759b7eb6e1298a0c3b4246'),
    'efficient_ce.py': ('81beadb569f86ad08874c9918b1bc004c5943f2734f6b1f769e61e179526c935',
                         '41024560fff24e2ccdd8dd0b857f093e00cef12be7d15ed0eeb1ade6dc0103d2'),
    'mtp.py': ('6f26156e6d5fb7657953081b17bd34e91e4c8cac88b3cd5b25b10b6724d515ef',
                'ccf0f1db10e0f8fa8c778427ffc02447010293bd80d9a6c65a62699b96e6d3e2'),
}


def before_shared_ce(current):
    policy = current.get('linear_ce') or {}
    if 'shared_mtp' in policy or 'liger_mode' in policy:
        return None
    required = {'projection.py', 'loss_config.py'}
    if current.get('mtp'):
        required.add('mtp.py')
    if policy.get('backend') in ('streamed', 'cut'):
        required.add('efficient_ce.py')
    if not required <= current.get('source_sha256', {}).keys():
        return None
    return _before_source_change(current, SHARED_CE, anchor='projection.py')


# Hybrid CE is an opt-in FP32 policy; all older CE policies retain the
# exact same execution. New hybrid checkpoints pin their additional module
# and may not fall back to any older source signature.
HYBRID_CE = {
    'projection.py': ('5d72b4b7f4f025895f1209e56f97d18be01e6378c26e7cd65f93ec7ab04d73a8',
                       'd41a3134bad73ef14de20ff189c16aa48dd6070bc7bdc28024e9ce633941df1f'),
    'loss_config.py': ('2aad82445a94fa57614bf0e07a2a272d106accf8ee759b7eb6e1298a0c3b4246',
                        '8ee5967258eb3a5ac12972932b64c8f8354dd2fe76bae413f431e76ef27791f3'),
    'engine/devices.py': ('f12226d30b0ae8bf5b8fbca631c3fd7e53e3e0fb817c680d50ce591258aaf63d',
                           '580888f4bba521f44221967049fc923a5e9f64fdbd57d4657d37297efd84ad09'),
    'engine/signature.py': ('eb12e71911a63384e07a2aec37c53f0704f16cf3bdf6646c08bfa1fc5a9bbcd2',
                             'eed90946e0765eba076552bb80e30f4afdaeee66b0bcff33600fc35a43f6ec09'),
}


def before_hybrid_ce(current):
    sources = current.get('source_sha256', {})
    if (current.get('linear_ce') or {}).get('backend') == 'fused-hybrid' or 'hybrid_ce.py' in sources:
        return None
    # RL signatures record the engine files without the supervised CE pair.
    # Each pair is all-or-nothing; remaining source pins are matched exactly.
    changed = sources.keys() & HYBRID_CE.keys()
    for pair in ({'projection.py', 'loss_config.py'}, {'engine/devices.py', 'engine/signature.py'}):
        if changed & pair and not pair <= changed:
            return None
    return _before_source_change(current, HYBRID_CE, anchor=next(iter(changed))) if changed else None


# Plan now distinguishes an omitted CPU prefetch/async checkpoint flag
# from an explicit zero. The two changes are parser defaults under
# planner=True only; training and packed probes/backends are identical.
PLAN_PREFETCH_DEFAULTS = {
    'execution.py': (CPT_EXECUTION['execution.py'][1],
                     '6d32b0ef362977105401b48a675507493ff7d26723ae239300901f168985ed20'),
}


# The LastKV adapter now offers a training-only decoder call seam. With no
# compiled region installed it invokes the identical original decoder body.
LASTKV_COMPILE_SEAM = {
    'lastkv.py': ('576cdb62ea1581b811754925c09f8199dfa5d642b8f44ad985782d45d6d3fdd4',
                  'a719335895811f3ada11c9628e6524e068a3bb395a641c472c39c3e8de6a4b54'),
}


# Resumed legacy Liger jobs retain their original scope; Flash attention
# and legacy Liger retain their exact old math.
# Never reinterpret an old checkpoint as having compiled its Loop/MTP norms.
LIGER_OPS_COVERAGE = {
    'kernels.py': ('05e7ef3c9f5e2d23a3a960132ac3ebccbdccc5f261fe0eebb6dbc0926ba0e00c',
                   'd5d6a2a8ec509a1f2ac85a2eb1fe2b253ff07cd496580975a3313f448a0b2b4f'),
}


def before_liger_ops_coverage(current):
    kernels = current.get('decoder_kernels') or {}
    if not kernels or (kernels.get('fused_ops') == 'liger' and kernels.get('liger_scope') != 'decoder-v1'):
        return None
    prior = _before_source_change(current, LIGER_OPS_COVERAGE, anchor='kernels.py')
    if prior is not None and kernels.get('liger_scope') == 'decoder-v1':
        settings = dict(kernels)
        del settings['liger_scope']
        prior['decoder_kernels'] = settings
    return prior

# The independent saved-activation offload release retained the training
# objective and legacy full-recompute+offload spelling. Offloading and
# recomputation location are runtime storage policies, not model state.
INDEPENDENT_OFFLOAD = {
    'activations.py': ('ab373322c3fb0e6bf9f0b3fa4b91e6f985e7f8546cd0a5e50b92c46c0556adbb',
                       '2d44e63cfd6dfa5879ab8985863b9d0292d92fc8b12751f3e48148fb40bbe2ab'),
}


def before_independent_offload(current):
    return _before_source_change(current, INDEPENDENT_OFFLOAD, anchor='activations.py')


# The rank planner extraction preserves the serialized assignment exactly.
# LastKV shares only identical forward masks; checkpoint replay rebuilds the
# original masks. In MTP only host-proven all-valid rectangular decoder rows
# can use the causal no-padding path. Packed MTP preserves independent
# sample/hop computation, labels, objective and zero tails. H2D events are
# only an untimed witness.
PACKING_RUNTIME = {
    'activations.py': (INDEPENDENT_OFFLOAD['activations.py'][1],
                       'ef8fc41ee90803092a5196bf7335f4a35361340bcdae605f0f0966d9a1b5fb49'),
    'token_batching.py': (PHYSICAL_PADDED_BFD['token_batching.py'][1],
                          'de15743609ab948ddab06385d83cb66da14752d1f5eebba2413517f4f10e33f5'),
    'lastkv.py': ('a719335895811f3ada11c9628e6524e068a3bb395a641c472c39c3e8de6a4b54',
                  'd51aef59b88c1c5ea87e951dc9273c727d9cc18c2001f1dc0d13520ca25eaecb'),
    'mtp.py': ('ccf0f1db10e0f8fa8c778427ffc02447010293bd80d9a6c65a62699b96e6d3e2',
               'bab67eb210dca11f2dd095e89b2c4f4ec1d64fcb55c748d4b47f923c8a526a96'),
}


def before_packing_runtime(current):
    sources = current.get('source_sha256', {})
    changed = sources.keys() & PACKING_RUNTIME.keys()
    if not changed:
        return None
    if ('batching' in current and 'token_batching.py' not in sources
            or current.get('mtp') and 'mtp.py' not in sources
            or (current.get('architecture') or {}).get('lastkv_chunk_size') and 'lastkv.py' not in sources):
        return None
    return _before_source_change(current, PACKING_RUNTIME, anchor=next(iter(changed)))


# Exact source transition: only document-local execution grouping changes.
# Compact MTP batches token-wise projections around isolated SDPA segments,
# LastKV may batch exact equal rows in supported single-device layouts, and
# only canonical right-padding provenance permits removing the mask. Labels,
# denominators, objective weights and saved architecture remain unchanged.
PACKED_PROJECTION_BATCH = {
    'train.py': ('f14f496f393b4678cd59241e881c15d06cfb48349eac6438b0e8e233fdb0aa61',
                  '8883e7521ba878900bae1eb3c5d7247d64923cdc336349ddf74ee5bdecd4378c'),
    'activations.py': ('ef8fc41ee90803092a5196bf7335f4a35361340bcdae605f0f0966d9a1b5fb49',
                        'c2f0a68c733a284ecad68a46f98a3bf416a1d80327147cb0dae833ce9013d7b1'),
    'execution.py': ('6d32b0ef362977105401b48a675507493ff7d26723ae239300901f168985ed20',
                      'c87a931bba6c542da131e0e61afbb37474ea807f2efb451148d4d87df6767439'),
    'lastkv.py': ('d51aef59b88c1c5ea87e951dc9273c727d9cc18c2001f1dc0d13520ca25eaecb',
                   '73a68bed4533b04473be079e8972aca212d3eb7ebfde3a01623b650bc40d542a'),
    'mtp.py': ('bab67eb210dca11f2dd095e89b2c4f4ec1d64fcb55c748d4b47f923c8a526a96',
                'c848dd1c698aea2276817d85b20aa4ab6c7edf67533f345dbf0ded7be76f168f'),
}


def before_packed_projection_batch(current):
    sources = current.get('source_sha256', {})
    changed = sources.keys() & PACKED_PROJECTION_BATCH.keys()
    if not changed:
        return None
    if (current.get('mtp') and 'mtp.py' not in sources
            or (current.get('architecture') or {}).get('lastkv_chunk_size') and 'lastkv.py' not in sources
            or current.get('packed_execution') and 'execution.py' not in sources):
        return None
    return _before_source_change(current, PACKED_PROJECTION_BATCH, anchor=next(iter(changed)))


# Checkpoint storage and periodic Hub publication change no model, optimizer or update semantics.
CHECKPOINT_STORAGE = {
    'train.py': ('8883e7521ba878900bae1eb3c5d7247d64923cdc336349ddf74ee5bdecd4378c',
                 '7797ec0093c72b0f3f926d615052ae932cd7fbb75825d2727d5065729c511ad8'),
    'engine/checkpoints.py': ('49431aca34240091c2036be25a6144e95943ddeb42ba0b9d46f9f89f8178293b',
                              '7d93aea4918143ec0300c4e9b52efbc78626d4b7a3284659e476dd0eb536f5c2'),
    'engine/options.py': ('e376810b261513e5ddc3a0abf0b9f054a40ce535824bbcd8a1e4d66d0ee84701',
                          'c2a542ae6f9e5913bf67083ee50512864d45a5521532be7693cb0c02039429de'),
    'rl.py': ('6009456a5250dbc22bb360724c9b64977594e342729141def6f370a5d4193c37',
              '0f6c319f3008ff5b1f9f04c684a888db1014c9ef29697d2fcf96588ed32e0091'),
}


# Default-model selection is resolved before loading a recorded checkpoint.
# Host-RAM preflight and using a recorded parent lineage do not change any
# optimizer update. LastKV padding changes are inference-only; the non-MTP safety guard alters
# training only for configurations whose right-padding fast path was unsafe.
MODEL_RUNTIME_FIXES = {
    'qwen.py': ('219722b7dd238310b916839e20b039f77df933d9115be3467035dad9d13b6036',
        '216d8f74668e80a3fb1a5681928e2c5898b777197a270645777637c4fa71b08b'),
    'train.py': ('7797ec0093c72b0f3f926d615052ae932cd7fbb75825d2727d5065729c511ad8',
        'e4f5e2e35bdb0258372100876576ea7913852737fddc163cd04fc50fc7baf51c'),
    'lastkv.py': ('73a68bed4533b04473be079e8972aca212d3eb7ebfde3a01623b650bc40d542a',
        '13897bf020f48dd63f5db5d470872fc384f5cb89bb7e82a652df94cc431ea431'),
    'rl.py': ('0f6c319f3008ff5b1f9f04c684a888db1014c9ef29697d2fcf96588ed32e0091',
        'e2d26d1cd35ee2ab789218d9c3ae29eb8afc1790d631a3b9e99bb8e1dd738284'),
}


def before_model_runtime_fixes(current):
    sources = current.get('source_sha256', {})
    used = sources.keys() & MODEL_RUNTIME_FIXES.keys()
    required = {'qwen.py', 'train.py'}
    if current.get('stage') == 'rl':
        required.add('rl.py')
    if (current.get('architecture') or {}).get('lastkv_chunk_size'):
        required.add('lastkv.py')
    if not required <= used or any(sources[name] != MODEL_RUNTIME_FIXES[name][1] for name in used):
        return None
    if (current.get('architecture') or {}).get('lastkv_chunk_size') and not current.get('mtp'):
        from .qwen import REVISIONS

        # Without MTP the previous trainer ignored this mask guard. Preserve
        # old resumes only when the exact official, zero-dropout SDPA config
        # proves the new guard would have been true; otherwise use old code.
        model = current.get('model')
        if (current.get('float8') or current.get('attention_backend') != 'sdpa'
                or model not in REVISIONS or current.get('revision') != REVISIONS[model]):
            return None
    return _before_source_change(current, MODEL_RUNTIME_FIXES, anchor='qwen.py')


# The new fresh-run rates add groups only for config v2. Explicit v1 configs
# retain the exact previous assignments, rates and optimizer state layout.
MIX_ADAPTATION_RATES = {
    'optimizer_mix.py': ('adebddb16e350e1223aa85063a0d04c11139f433f0b1db9093a7814b03c446d4',
        'd8168a602fd2b8e834177014f9fc297c566167fd97a487b063dddf708b84b21f'),
    'mixed_optimizer.py': ('1533fff26b5545854a229386b077b29fc7e7063b33cb7ba7b8edcce16df2e9e8',
        '6b0cf590d8d2d2e8541f4fab874ce977c6de6034ff3c83c2b2744a869f18b0ae'),
}


def before_mix_adaptation_rates(current):
    config = current.get('optimizer_mix')
    sources = current.get('source_sha256', {})
    if (current.get('optimizer') != 'kai-mixed-optimizer-fp32-v1'
            or not isinstance(config, dict) or config.get('version') != 1
            or any(sources.get(name) != pair[1] for name, pair in MIX_ADAPTATION_RATES.items())):
        return None
    return dict(current, source_sha256={
        **sources, **{name: pair[0] for name, pair in MIX_ADAPTATION_RATES.items()}})


# Completed CPT-to-CPT initialization changes only fresh-run lineage. Existing
# resume restores the same parameters, optimizer, cursor and data signature.
CPT_CONTINUATION_SOURCES = {
    'train.py': ('e4f5e2e35bdb0258372100876576ea7913852737fddc163cd04fc50fc7baf51c',
        '9f0c40e4adfa5c081a8450397469ca82dd543694635e255e049893f385662fc7'),
    'full.py': ('625f8e3904b91a1f5919de5bb12759d3583095474ccbd73f95fb6451897c8521',
        '911dd326deebdcb292e6a75ed3260c6b799de84bd16efebcdc8bf435c2a221b9'),
    'engine/options.py': ('c2a542ae6f9e5913bf67083ee50512864d45a5521532be7693cb0c02039429de',
        'c83026e51fbd8b4eb163caacc89e3e3b1686d32094744d384b889e6e0966ab6a'),
    'lineage.py': ('da334ef37c3e82e40df74e738f497e698c53ada65ca0be2c0cfe97ae0dd8b0f8',
        '59a1e8a49c7bd6c1079c32b57f3ab1bd3ef29fd43e05d25899fe58f6249fa0e5'),
}


# Learning-rate telemetry only; schedule, optimizer updates and cursor are unchanged.
LR_TELEMETRY = {
    'train.py': ('9f0c40e4adfa5c081a8450397469ca82dd543694635e255e049893f385662fc7',
        '4a5282218504a73373be78610c3349e919363ba94c5c4e928e30678e7733b916'),
    'rl.py': ('e2d26d1cd35ee2ab789218d9c3ae29eb8afc1790d631a3b9e99bb8e1dd738284',
        'c065b2193c1255db36aaddd584a3b593d278ee0ee1b17806d3acdf50162c19fb'),
}


def before_lr_telemetry(current):
    sources = current.get('source_sha256', {})
    required = {'train.py', 'rl.py'} if current.get('stage') == 'rl' else {'train.py'}
    if not required <= sources.keys():
        return None
    return _before_source_change(current, LR_TELEMETRY)


# CPT monitoring continues the same run using checkpoint metadata, without
# changing weight transfer, optimizer updates, the local cursor or data lineage.
CPT_WANDB_CONTINUOUS = {
    'train.py': ('4a5282218504a73373be78610c3349e919363ba94c5c4e928e30678e7733b916',
        '83a0ef9fa239d42f8bbf4eaca120a6614745deb90e43d3abb5f7f3e8e1a62e38'),
    'full.py': ('911dd326deebdcb292e6a75ed3260c6b799de84bd16efebcdc8bf435c2a221b9',
        '2c7753dad53805f6ff42fb9cee6a11d2b52ee3c2fbeb6b5829a62d55b4ce5137'),
}


def before_cpt_wandb_continuous(current):
    sources = current.get('source_sha256', {})
    if not CPT_WANDB_CONTINUOUS.keys() <= sources.keys():
        return None
    return _before_source_change(current, CPT_WANDB_CONTINUOUS)


# The insurance timer affects only durable checkpoints and their publication.
# The ordinary optimizer, data cursor, schedule and signature stay exact.
CHECKPOINT_TIMER = {
    'train.py': ('83a0ef9fa239d42f8bbf4eaca120a6614745deb90e43d3abb5f7f3e8e1a62e38',
        'ab96d7776676a06ea7cb9832331c651556cf1add2d726c44ad50db3ae46ffae7'),
    'rl.py': ('c065b2193c1255db36aaddd584a3b593d278ee0ee1b17806d3acdf50162c19fb',
        'd17781eb7b4e34878e6035487337140f2217c8b07b1cfb396db219368c645771'),
}


def before_checkpoint_timer(current):
    sources = current.get('source_sha256', {})
    required = {'train.py', 'rl.py'} if current.get('stage') == 'rl' else {'train.py'}
    if not required <= sources.keys():
        return None
    return _before_source_change(current, CHECKPOINT_TIMER)


# Fresh context defaults changed from 2048 to 4096. Existing resumes
# restore the recorded window (or legacy SFT/QAT run metadata), while
# all actual data/cursor/optimizer and model checks remain unchanged.
CONTEXT_DEFAULT = {
    'engine/options.py': ('c83026e51fbd8b4eb163caacc89e3e3b1686d32094744d384b889e6e0966ab6a',
                          '7d729acb7a0200228d7ad1b6eb9de09772c5dc8fe93fffc6474079033b0507b2'),
    'engine/signature.py': ('eed90946e0765eba076552bb80e30f4afdaeee66b0bcff33600fc35a43f6ec09',
                            '065821376033a13d3c1faf37d2484513177761facde00faf813b4be9e140adcb'),
    'engine/checkpoints.py': ('7d93aea4918143ec0300c4e9b52efbc78626d4b7a3284659e476dd0eb536f5c2',
                              '47be0fdcd4c43afff974a3fc2cc716fb4698891e56aa679d29b26d19d8b8fb96'),
}


def before_context_default(current, previous):
    sources = current.get('source_sha256', {})
    older = previous.get('source_sha256', {})
    if (not CONTEXT_DEFAULT.keys() <= sources.keys()
            or not any(older.get(name) != pair[1] for name, pair in CONTEXT_DEFAULT.items())):
        return None
    prior = _before_source_change(current, CONTEXT_DEFAULT, anchor='engine/options.py')
    # Old non-CPT full training signatures have no configured window field,
    # but their effective data/supervision fingerprints must still match.
    if prior is not None and current.get('stage') in ('sft', 'qat') and 'max_length' not in previous:
        prior.pop('max_length', None)
    return prior


# Legacy LastKV cache adapter no longer owns a reference to itself. The
# cache API, tensors, gradient computation and optimizer update are unchanged.
LASTKV_CACHE_LIFETIME = {
    'lastkv.py': ('8c002aa02e756de268deb07ca1cd5f3302b33ad1e717cd098ca6342e97bd3928',
                  'b55d9490eeb3b9a0454dc8635b43ee64949dbb16ac117172f2175355555c33db'),
}


# Source-only lifetime changes: no arithmetic, weight, or optimizer state changes.
MEMORY_LIFETIME = {
    'loop_cache.py': ('65b7cdca13d77e049599e7ba8a85d46aea137e1ae262fbee083675d375968a71',
                       'd853d8f0aba3e22d8df7f6bec038de4f55563dc67d8a9fa774d05284e46dab6c'),
    'muon_precision.py': ('dddbb41102ab4b9ec82ff528e031b9b9c9a9ed083b4e34257aece9c2b3cf89b9',
                       '84ea4f2b694fd3e4fe69d0b081ba67e6507926785b5e6ba8636c85a49ab1e172'),
    'fsdp_optimizers.py': ('bb3e9e5174ee1b9cfeb9b12ca0cbfed3824e8fe88d8807588285dd807ef21d4e',
                       'bfeeedeb75b60049140ee5269a967a3bceda23e02db95d0700fc6bb022638b6f'),
    'lion.py': ('9b157f7a5f18d1446dd2a7e25fc540099a2570bf3e72dc831c39c1652727d61b',
                       'd0cf9192893fcacd2bc65658d3881cb09510fe5d5fc7fcbda88a5954fe85386e'),
}


# MP pipeline's preflight now estimates the actual configured accumulation.
# Neither the pipeline backward nor any optimizer update has changed.
MP_PIPELINE_PREFLIGHT_ACCUMULATION = {
    'mp_pipeline.py': ('eaa7671f50a43efaea63fa5b69d5524ae15c913216d51fdd564b112faeec4239',
                       'e1070eac7d6cd319a7212c035159fc5a8129ed053953515be3f0f06297c9ab23'),
}


def pre_cpt_tokens_match(previous, current):
    """Match resume signatures without accepting a missing execution pin."""
    if not isinstance(current, dict) or not _plan_storage_pin_matches(current):
        return False
    return _pre_cpt_tokens_match(previous, current)


def _pre_cpt_tokens_match(previous, current):
    from .data_cache import resume_matches

    if not isinstance(previous, dict):
        return False
    sources, old = current.get('source_sha256', {}), previous.get('source_sha256', {})
    if (sources.get('mp_pipeline.py') == MP_PIPELINE_PREFLIGHT_ACCUMULATION['mp_pipeline.py'][1]
            and old.get('mp_pipeline.py') != MP_PIPELINE_PREFLIGHT_ACCUMULATION['mp_pipeline.py'][1]):
        prior = _before_source_change(current, MP_PIPELINE_PREFLIGHT_ACCUMULATION, anchor='mp_pipeline.py')
        return prior is not None and (resume_matches(previous, prior) or pre_cpt_tokens_match(previous, prior))
    for name, (before, after) in MEMORY_LIFETIME.items():
        if sources.get(name) == after and old.get(name) != after:
            prior = dict(current, source_sha256={**sources, name: before})
            return resume_matches(previous, prior) or pre_cpt_tokens_match(previous, prior)
    if (sources.get('lastkv.py') == LASTKV_CACHE_LIFETIME['lastkv.py'][1]
            and old.get('lastkv.py') != LASTKV_CACHE_LIFETIME['lastkv.py'][1]):
        prior = _before_source_change(current, LASTKV_CACHE_LIFETIME, anchor='lastkv.py')
        return prior is not None and (resume_matches(previous, prior) or pre_cpt_tokens_match(previous, prior))
    if any(sources.get(name) == pair[1] and old.get(name) != pair[1]
           for name, pair in CONTEXT_DEFAULT.items()):
        prior = before_context_default(current, previous)
        return prior is not None and (resume_matches(previous, prior) or pre_cpt_tokens_match(previous, prior))
    if any(sources.get(name) == pair[1] and old.get(name) != pair[1]
           for name, pair in CHECKPOINT_TIMER.items()):
        prior = before_checkpoint_timer(current)
        return prior is not None and (resume_matches(previous, prior) or pre_cpt_tokens_match(previous, prior))
    if any(sources.get(name) == pair[1] and old.get(name) != pair[1]
           for name, pair in CPT_WANDB_CONTINUOUS.items()):
        prior = before_cpt_wandb_continuous(current)
        return prior is not None and (resume_matches(previous, prior) or pre_cpt_tokens_match(previous, prior))
    if any(sources.get(name) == pair[1] and old.get(name) != pair[1]
           for name, pair in LR_TELEMETRY.items()):
        prior = before_lr_telemetry(current)
        return prior is not None and (resume_matches(previous, prior) or pre_cpt_tokens_match(previous, prior))
    if any(sources.get(name) == pair[1] and old.get(name) != pair[1]
           for name, pair in CPT_CONTINUATION_SOURCES.items()):
        prior = _before_source_change(current, CPT_CONTINUATION_SOURCES, anchor='train.py')
        return prior is not None and (resume_matches(previous, prior) or pre_cpt_tokens_match(previous, prior))
    if any(sources.get(name) == pair[1] and old.get(name) != pair[1]
           for name, pair in MODEL_RUNTIME_FIXES.items()):
        prior = before_model_runtime_fixes(current)
        return prior is not None and (resume_matches(previous, prior) or pre_cpt_tokens_match(previous, prior))
    if any(sources.get(name) == pair[1] and old.get(name) != pair[1]
           for name, pair in MIX_ADAPTATION_RATES.items()):
        prior = before_mix_adaptation_rates(current)
        return prior is not None and (resume_matches(previous, prior) or pre_cpt_tokens_match(previous, prior))
    if any(sources.get(name) == pair[1] and old.get(name) != pair[1]
           for name, pair in CHECKPOINT_STORAGE.items()):
        anchor = 'train.py' if 'train.py' in sources else 'engine/checkpoints.py'
        prior = _before_source_change(current, CHECKPOINT_STORAGE, anchor=anchor)
        return prior is not None and (resume_matches(previous, prior) or pre_cpt_tokens_match(previous, prior))
    if any(sources.get(name) == pair[1] and old.get(name) != pair[1]
           for name, pair in PACKED_PROJECTION_BATCH.items()):
        prior = before_packed_projection_batch(current)
        return prior is not None and (resume_matches(previous, prior) or pre_cpt_tokens_match(previous, prior))
    if (current.get('source_sha256', {}).get('execution.py') == PLAN_PREFETCH_DEFAULTS['execution.py'][1]
            and previous.get('source_sha256', {}).get('execution.py') != PLAN_PREFETCH_DEFAULTS['execution.py'][1]):
        prior = _before_source_change(current, PLAN_PREFETCH_DEFAULTS, anchor='execution.py')
        return prior is not None and (resume_matches(previous, prior) or pre_cpt_tokens_match(previous, prior))
    if any(sources.get(name) == pair[1] and old.get(name) != pair[1]
           for name, pair in HYBRID_CE.items()):
        prior = before_hybrid_ce(current)
        return prior is not None and (resume_matches(previous, prior) or pre_cpt_tokens_match(previous, prior))
    if any(sources.get(name) == pair[1] and old.get(name) != pair[1]
           for name, pair in PACKING_RUNTIME.items()):
        prior = before_packing_runtime(current)
        return prior is not None and (resume_matches(previous, prior) or pre_cpt_tokens_match(previous, prior))
    if (sources.get('activations.py') == INDEPENDENT_OFFLOAD['activations.py'][1]
            and old.get('activations.py') != INDEPENDENT_OFFLOAD['activations.py'][1]):
        prior = before_independent_offload(current)
        return prior is not None and (resume_matches(previous, prior) or pre_cpt_tokens_match(previous, prior))
    if (current.get('source_sha256', {}).get('lastkv.py') == LASTKV_COMPILE_SEAM['lastkv.py'][1]
            and previous.get('source_sha256', {}).get('lastkv.py') != LASTKV_COMPILE_SEAM['lastkv.py'][1]):
        prior = _before_source_change(current, LASTKV_COMPILE_SEAM, anchor='lastkv.py')
        return prior is not None and (resume_matches(previous, prior) or pre_cpt_tokens_match(previous, prior))
    if (current.get('source_sha256', {}).get('kernels.py') == LIGER_OPS_COVERAGE['kernels.py'][1]
            and previous.get('source_sha256', {}).get('kernels.py') != LIGER_OPS_COVERAGE['kernels.py'][1]):
        prior = before_liger_ops_coverage(current)
        return prior is not None and (resume_matches(previous, prior) or pre_cpt_tokens_match(previous, prior))
    if (current.get('source_sha256', {}).get('projection.py') == SHARED_CE['projection.py'][1]
            and previous.get('source_sha256', {}).get('projection.py') != SHARED_CE['projection.py'][1]):
        prior = before_shared_ce(current)
        return prior is not None and (resume_matches(previous, prior) or pre_cpt_tokens_match(previous, prior))
    if (current.get('source_sha256', {}).get('engine/policy.py') == PHYSICAL_PADDED_BFD['engine/policy.py'][1]
            and previous.get('source_sha256', {}).get('engine/policy.py') != PHYSICAL_PADDED_BFD['engine/policy.py'][1]):
        prior = before_physical_padded_bfd(current)
        return prior is not None and (resume_matches(previous, prior) or pre_cpt_tokens_match(previous, prior))
    if (current.get('source_sha256', {}).get('projection.py') == LIGER_WORKSPACE['projection.py'][1]
            and previous.get('source_sha256', {}).get('projection.py') != LIGER_WORKSPACE['projection.py'][1]):
        prior = before_liger_workspace(current)
        return prior is not None and (resume_matches(previous, prior) or pre_cpt_tokens_match(previous, prior))
    if (current.get('source_sha256', {}).get('mp_pipeline.py') == MP_STREAM_OWNERSHIP['mp_pipeline.py'][1]
            and previous.get('source_sha256', {}).get('mp_pipeline.py') != MP_STREAM_OWNERSHIP['mp_pipeline.py'][1]):
        prior = before_mp_stream_ownership(current)
        return prior is not None and (resume_matches(previous, prior) or pre_cpt_tokens_match(previous, prior))
    if (current.get('stage') == 'rl'
            and current.get('source_sha256', {}).get('rl.py') == RL_ROLLOUT['rl.py']
            and previous.get('source_sha256', {}).get('rl.py') != RL_ROLLOUT['rl.py']):
        prior = before_rl_rollout(current)
        return prior is not None and (resume_matches(previous, prior) or pre_cpt_tokens_match(previous, prior))
    if current.get('source_sha256', {}).get('train.py') == CHECKPOINT_CONSISTENCY['train.py'][1]:
        prior = before_checkpoint_consistency(current)
        return prior is not None and (resume_matches(previous, prior) or pre_cpt_tokens_match(previous, prior))
    if current.get('source_sha256', {}).get('engine/signature.py') == CPT_EXECUTION['engine/signature.py'][1]:
        prior = before_cpt_execution(current)
        return prior is not None and (resume_matches(previous, prior) or pre_cpt_tokens_match(previous, prior))
    if current.get('source_sha256', {}).get('engine/signature.py') == LASTKV_OFF['engine/signature.py'][1]:
        prior = before_lastkv(current)
        return prior is not None and (resume_matches(previous, prior) or pre_cpt_tokens_match(previous, prior))
    if current.get('source_sha256', {}).get('engine/signature.py') == FSDP_POLICIES['engine/signature.py'][1]:
        prior = before_fsdp_policies(current)
        return prior is not None and (resume_matches(previous, prior) or pre_cpt_tokens_match(previous, prior))
    if current.get('source_sha256', {}).get('train.py') == NWAY_MP['train.py'][1]:
        prior = before_nway_mp(current)
        return prior is not None and (resume_matches(previous, prior) or pre_cpt_tokens_match(previous, prior))
    if current.get('source_sha256', {}).get('train.py') == ENGINE_SPLIT['train.py']:
        prior_execution = _before_source_change(current, COMPILE_EXECUTION, anchor='execution.py')
        if prior_execution is not None:
            return resume_matches(previous, prior_execution) or pre_cpt_tokens_match(previous, prior_execution)
        if (current.get('batching') or {}).get('grouping') is not None:
            return False
        old_policy = _before_source_change(current, LENGTH_BUCKETS, anchor='engine/policy.py')
        if old_policy is not None:
            if before_engine_split(old_policy) is None:
                return False
            return resume_matches(previous, old_policy) or pre_cpt_tokens_match(previous, old_policy)
        prior = before_engine_split(current)
        if prior is None:
            return False
        if 'packed_execution' in current:
            old_probe = _before_source_change(current, PACKED_CONV_PROBE, anchor='varlen_gdn.py')
            if old_probe is not None:
                return resume_matches(previous, old_probe) or pre_cpt_tokens_match(previous, old_probe)
        return resume_matches(previous, prior) or pre_cpt_tokens_match(previous, prior)
    prior = before_execution(previous, current)
    if prior is not None and (resume_matches(previous, prior) or _pre_cpt_tokens_match(previous, prior)):
        return True
    sources = current.get('source_sha256', {})
    if (sources.get('train.py') == PRE_EXECUTION['train.py']
            and sources.get('plan_storage.py') == INTEGRATED_EXECUTION['plan_storage.py']):
        for bridge in (before_scalable_packing, before_plan_storage_signature):
            prior_packing = bridge(current)
            if prior_packing is not None and (resume_matches(previous, prior_packing)
                                              or _pre_cpt_tokens_match(previous, prior_packing)):
                return True
    prior_trainer = before_trainer_signature_integration(current, previous)
    if prior_trainer is not None and (resume_matches(previous, prior_trainer)
                                      or _pre_cpt_tokens_match(previous, prior_trainer)):
        return True
    prior_pre_merge = before_multi_dataset_validation_pre_merge(current)
    if prior_pre_merge is not None and (previous == prior_pre_merge or resume_matches(previous, prior_pre_merge)
                                        or _pre_cpt_tokens_match(previous, prior_pre_merge)):
        return True
    prior = before_multi_dataset_validation(current)
    if prior is not None and (previous == prior or resume_matches(previous, prior)
                              or _pre_cpt_tokens_match(previous, prior)):
        return True
    prior_variable = before_variable_length(current, previous)
    if prior_variable is not None and (previous == prior_variable
                                       or resume_matches(previous, prior_variable)
                                       or _pre_cpt_tokens_match(previous, prior_variable)):
        return True
    prior = _before_source_change(current, UNIFIED_CE)
    if prior is not None and (resume_matches(previous, prior) or _pre_cpt_tokens_match(previous, prior)):
        return True
    prior = _before_source_change(current, GDN_WARMUP)
    if prior is not None and (resume_matches(previous, prior) or _pre_cpt_tokens_match(previous, prior)):
        return True
    # Old supervised runs retain their padded projection and reduction order.
    # RL shares train.py but never enters the supervised loss path.
    if 'linear_ce' not in current:
        prior = _before_source_change(current, LINEAR_CE)
        if prior is not None:
            sources = prior['source_sha256']
            if current.get('stage') == 'rl' or LINEAR_CE_SOURCES.items() <= sources.items():
                if current.get('stage') != 'rl':
                    for name in LINEAR_CE_SOURCES:
                        del sources[name]
                if resume_matches(previous, prior) or _pre_cpt_tokens_match(previous, prior):
                    return True
    prior = _before_source_change(current, BEST_PLE_RESTORE)
    if prior is not None and (resume_matches(previous, prior) or _pre_cpt_tokens_match(previous, prior)):
        return True
    if not (current.get('architecture') or {}).get('s0'):
        prior = _before_source_change(current, S0_OFF)
        if prior is not None and (resume_matches(previous, prior) or _pre_cpt_tokens_match(previous, prior)):
            return True
    if ((current.get('architecture') or {}).get('loop_lora_version', 1) in (1, 2)
            and current.get('source_sha256', {}).get('train.py') == BLOCK_ATTNRES_OFF['train.py'][1]):
        prior = _before_source_change(current, LOOP_SHARED_NORMS, anchor='full.py')
        if prior is not None and (resume_matches(previous, prior) or _pre_cpt_tokens_match(previous, prior)):
            return True
    if not (current.get('architecture') or {}).get('block_attnres'):
        prior = _before_source_change(current, BLOCK_ATTNRES_OFF)
        if prior is not None and (resume_matches(previous, prior) or _pre_cpt_tokens_match(previous, prior)):
            return True
    if 'loop_lora_version' not in (current.get('architecture') or {}):
        prior = _before_source_change(current, LOOP_LORA_V1)
        if prior is not None and (resume_matches(previous, prior) or _pre_cpt_tokens_match(previous, prior)):
            return True
    if not (current.get('architecture') or {}).get('loop_lora'):
        prior = _before_source_change(current, LOOP_LORA_OFF)
        if prior is not None and (resume_matches(previous, prior) or _pre_cpt_tokens_match(previous, prior)):
            return True
    prior = _before_source_change(current, CLI_CLEANUP)
    if prior is not None and (resume_matches(previous, prior) or _pre_cpt_tokens_match(previous, prior)):
        return True
    if not (current.get('architecture') or {}).get('esc'):
        prior = _before_source_change(current, ESC_OFF)
        if prior is not None and (resume_matches(previous, prior) or _pre_cpt_tokens_match(previous, prior)):
            return True
    prior_sync = before_cpu_sync_optimizations(current)
    if prior_sync is not None and (previous == prior_sync
                                   or resume_matches(previous, prior_sync)
                                   or _pre_cpt_tokens_match(previous, prior_sync)):
        return True
    prior_sampling = before_validation_sampling(current)
    if prior_sampling is not None and (previous == prior_sampling
                                       or resume_matches(previous, prior_sampling)
                                       or _pre_cpt_tokens_match(previous, prior_sampling)):
        return True
    prior_auto = before_auto_validation(current)
    if prior_auto is not None and (previous == prior_auto
                                   or resume_matches(previous, prior_auto)
                                   or _pre_cpt_tokens_match(previous, prior_auto)):
        return True
    prior_validation = before_periodic_validation(current)
    if prior_validation is not None and (previous == prior_validation
                                        or resume_matches(previous, prior_validation)
                                        or _pre_cpt_tokens_match(previous, prior_validation)):
        return True
    prior_finalize = before_finalize_recovery(current)
    if prior_finalize is not None and (previous == prior_finalize
                                       or resume_matches(previous, prior_finalize)
                                       or _pre_cpt_tokens_match(previous, prior_finalize)):
        return True
    for prior in (before_rebase_loop_parent(current), before_rebase_upstream_parent(current)):
        if prior is not None and (previous == prior or resume_matches(previous, prior)
                                  or _pre_cpt_tokens_match(previous, prior)):
            return True
    prior_safety = before_bad_batch_safety(current)
    if prior_safety is not None and (resume_matches(previous, prior_safety)
                                     or _pre_cpt_tokens_match(previous, prior_safety)):
        return True
    for prior in (before_loop_width_base(current), before_loop_width(current),
                  before_loop_width_draft(current)):
        if prior is not None and (resume_matches(previous, prior)
                                  or _pre_cpt_tokens_match(previous, prior)):
            return True
    prior_skip = before_skip_bad_batch(current)
    if prior_skip is not None and (resume_matches(previous, prior_skip)
                                   or _pre_cpt_tokens_match(previous, prior_skip)):
        return True
    prior_fp32 = before_muon_fp32(current)
    if prior_fp32 is not None and (resume_matches(previous, prior_fp32)
                                   or _pre_cpt_tokens_match(previous, prior_fp32)):
        return True
    prior_mix = before_mix_optimizer(current)
    if prior_mix is not None and (resume_matches(previous, prior_mix)
                                  or _pre_cpt_tokens_match(previous, prior_mix)):
        return True
    prior_optim = before_wsd_lion(current)
    if prior_optim is not None and (resume_matches(previous, prior_optim)
                                   or _pre_cpt_tokens_match(previous, prior_optim)):
        return True
    prior_features = before_model_feature_defaults(current)
    if prior_features is not None and (resume_matches(previous, prior_features)
                                       or _pre_cpt_tokens_match(previous, prior_features)):
        return True
    fixed = before_auto_lr_warmup(current)
    if fixed is not None and (resume_matches(previous, fixed) or _pre_cpt_tokens_match(previous, fixed)):
        return True
    before_warmup = before_lr_warmup(current)
    if before_warmup is not None and (resume_matches(previous, before_warmup)
                                       or _pre_cpt_tokens_match(previous, before_warmup)):
        return True
    prior_metrics = before_mtp_loss_metrics(current)
    if prior_metrics is not None and (resume_matches(previous, prior_metrics)
                                      or _pre_cpt_tokens_match(previous, prior_metrics)):
        return True
    prior_switches = before_positive_switches(current)
    if prior_switches is not None and (resume_matches(previous, prior_switches)
                                       or _pre_cpt_tokens_match(previous, prior_switches)):
        return True
    prior_layout = before_model_package(current)
    if prior_layout is not None and (resume_matches(previous, prior_layout)
                                     or _pre_cpt_tokens_match(previous, prior_layout)):
        return True
    old_name = before_loop_name(current)
    if old_name is not None and (resume_matches(previous, old_name)
                                 or _pre_cpt_tokens_match(previous, old_name)):
        return True
    legacy_ple = before_ple(current)
    if legacy_ple is not None and (resume_matches(previous, legacy_ple)
                                   or _pre_cpt_tokens_match(previous, legacy_ple)):
        return True
    sources = current.get('source_sha256', {})
    if sources.get('distributed.py') == NOTEBOOK_LAUNCHER[1]:
        prior = dict(current, source_sha256={**sources, 'distributed.py': NOTEBOOK_LAUNCHER[0]})
        if resume_matches(previous, prior) or _pre_cpt_tokens_match(previous, prior):
            return True
    ungated = before_gated_residual(current)
    if ungated is not None and (resume_matches(previous, ungated) or _pre_cpt_tokens_match(previous, ungated)):
        return True
    original = before_dual_loop(current)
    if original is not None and (resume_matches(previous, original) or _pre_cpt_tokens_match(previous, original)):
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
