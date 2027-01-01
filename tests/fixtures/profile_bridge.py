"""Keep historical source-pin tests anchored across the dependency-profile patch."""
from pathlib import Path


def live_expected(name, historical):
    from training.runtime_profile_compat import REVIEWED

    path = Path(name).as_posix()
    key = path.removeprefix('training/') if path.startswith('training/engine/') else (
        path if path.startswith('engine/') else Path(path).name)
    if key not in REVIEWED:
        return historical
    old, new = REVIEWED[key]
    assert historical == old, (key, historical, old)
    return new


def before_profile_sources(sources):
    """Reverse only exactly reviewed changes before exercising older bridges."""
    from training.runtime_profile_compat import REVIEWED, ADDED

    result = dict(sources)
    for name in REVIEWED.keys() & result.keys():
        old,new = REVIEWED[name]
        assert result[name] == new
        result[name] = old
    for name in ADDED.keys() & result.keys():
        assert result.pop(name) == ADDED[name]
    return result
