"""Reviewed source-only bridge for pre-profile exact-resume signatures.

Updated with the exact reviewed final source hashes of the combined patch.
Unknown source changes are never substituted with a historical value.
"""
from .runtime_identity import FIELD

# Filled in after the audited source changes. The combined integration pins
# additional model compatibility source hashes from the model adapter.
REVIEWED = {
    'engine/options.py': ('7d729acb7a0200228d7ad1b6eb9de09772c5dc8fe93fffc6474079033b0507b2',
        'af0c8f027f8b8c18828e06c92b7935b7d259e09ad49c33be81351cb79b27ef46'),
    'train.py': ('ab96d7776676a06ea7cb9832331c651556cf1add2d726c44ad50db3ae46ffae7',
        '7494bad56d0739339399bedac3b38fb9304f48596ee82adcc9367fb32f90d631'),
    'rl.py': ('d17781eb7b4e34878e6035487337140f2217c8b07b1cfb396db219368c645771',
        'dae81154fab75d27c64fea7cf9f5a859223f801167dbaeaee068e48956cfa908'),
    'lineage.py': ('59a1e8a49c7bd6c1079c32b57f3ab1bd3ef29fd43e05d25899fe58f6249fa0e5',
        'f281cef6dddfd7c3bfc15f195378a432c0c1c28a70135ff813ef192d96aa0b29'),
    'full.py': ('2c7753dad53805f6ff42fb9cee6a11d2b52ee3c2fbeb6b5829a62d55b4ce5137',
        '82e64169d772ae04076adee0f6e9bf58d10864be79b5611164f370dee32fa1b1'),
    'activations.py': ('c2f0a68c733a284ecad68a46f98a3bf416a1d80327147cb0dae833ce9013d7b1',
        '3072cb72fe337166dca224c8bed31731c7b9d0576180a297405c7f47087cfe6a'),
    'mp_pipeline.py': ('7ceaf2200c7aac7daaac47048aaa508c47df030a27859efccba8691a61a25cd0',
        'eaa7671f50a43efaea63fa5b69d5524ae15c913216d51fdd564b112faeec4239'),
    'engine/checkpoints.py': ('47be0fdcd4c43afff974a3fc2cc716fb4698891e56aa679d29b26d19d8b8fb96',
        'c9f1829f2afae04b3428a2f72dfd76ef4733ed193d4298a8218a39611e5ee691'),
    'forward.py': ('3bf0573a913c8b57f71f5cbab810a6ca45bffb1bc601e9a9d7206e0878cb07e2',
        'cd218944ebf43417772ed5f56ebe792ea6d444b6da6378c742993cad7365d062'),
    'gated_residual.py': ('d6b497134dfe8a59b9cc16c23fd1b30174027b928506108c5168773cc95a5af3',
        'cc556c2b6b3e8fe4e02c82a25e7a288ca17486afe8d2e1196267fe3eb7b1f27d'),
    'lastkv.py': ('13897bf020f48dd63f5db5d470872fc384f5cb89bb7e82a652df94cc431ea431',
        'b55d9490eeb3b9a0454dc8635b43ee64949dbb16ac117172f2175355555c33db'),
    'loop_cache.py': ('185c33bddb986ac87b1a9e4e118a71db2868a7157505a4cc84ed3e10a2c78348',
        '65b7cdca13d77e049599e7ba8a85d46aea137e1ae262fbee083675d375968a71'),
    'mtp.py': ('c848dd1c698aea2276817d85b20aa4ab6c7edf67533f345dbf0ded7be76f168f',
        '1a6ab7b41e72de590c0cc9c67ba737cfeccd52ad455c98e857362c6f931f66b6'),
    's0.py': ('715410e55fa73b9eee45d1189c739fad74a590d7a23b65dae322635692425798',
        'b1e20f7177373bbca4a071cdbfb262d2a630729aeaea861fc9f5aac4ac33fe6a'),
    'varlen.py': ('33a00567d0c14beab6fcf36a4cdb7f9a599a8a2d01f16220f2e7bdd16e26d76c',
        'fd3080febc12e2a5099f1dccd394eae1e92962972accd8b22040f89ec6fe0514'),
    'varlen_gdn.py': ('3ca278d72d6a55fb32a499fe041e27803f98e7ef58e27ca46bbc7beab33bbf1f',
        '71b9710ca6a564750f1255df8cf5af3b56e31de3c26e575c1194535b5fec49db'),
    'qwen.py': ('216d8f74668e80a3fb1a5681928e2c5898b777197a270645777637c4fa71b08b',
        '18f096bab950e4e5a783834468c08dda0a49300543d2c12dff08302c61e1b770'),
}
ADDED = {
    'runtime_identity.py': 'f8bec6cf37f8cdecadefac6b70f1b7a84b03f05631c9d607e264a1198fbd1e2b',
    'dependency_profiles.py': '3998c282604772b9c24a4e7bd670e7f093b85ad4263e965e82641ec92d0f103d',
    'hf_compat.py': 'c76fed173be304629ed2762294902809c920f29d10667d5179a1b46c86a8d97a',
}


def before_profile(previous, current):
    sources = current.get('source_sha256')
    older = previous.get('source_sha256')
    if not isinstance(sources,dict) or not isinstance(older,dict):
        return None
    if not ADDED.keys() <= sources.keys() or ADDED.keys() & older.keys():
        return None
    normalized = dict(current)
    normalized.pop(FIELD, None)
    source = dict(sources)
    for name,(old,new) in REVIEWED.items():
        if name in source:
            if source[name] != new:
                return None
            source[name] = old
    for name,digest in ADDED.items():
        if name in source:
            if source[name] != digest:
                return None
            source.pop(name)
    normalized['source_sha256'] = source
    # An exact old child run may be resumed with its explicit parent path;
    # the newly reported lineage is diagnostic, not a training-state change.
    parent, old_parent = normalized.get('parent'), previous.get('parent')
    if isinstance(parent, dict) and isinstance(old_parent, dict) and FIELD not in old_parent:
        parent = dict(parent)
        parent.pop(FIELD, None)
        normalized['parent'] = parent
    return normalized
