"""Both pinned profiles are exact and installer selection is fail-closed."""
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from training import dependency_profiles as profiles, setup_environment as setup


def test_profiles_match_versioned_requirements():
    for profile in profiles.PROFILES.values():
        root = profile.root_requirements.read_text()
        assert f'torch=={profile.torch}\n' in root
        assert f'-r {profile.requirements.relative_to(profiles.ROOT)}\n' in root
        actual = dict(line.split('==') for line in profile.requirements.read_text().splitlines()
                      if line.strip() and not line.startswith('#'))
        assert actual == profile.package_pins()


@pytest.mark.parametrize('python,torch,name', [
    ((3,12),'2.12.0+cu130','primary'),((3,11),'2.12.0+cu126','primary'),
    ((3,12),'2.12.0+cpu','primary'),((3,10,12),'2.11.0+cu128','legacy'),
    ((3,10),'2.11.0+cpu','legacy'),((3,10),'2.11.0','legacy'),
])
def test_exact_profile_for_runtime(python,torch,name):
    assert profiles.profile_for_runtime(python_version=python,torch_version=torch).name == name


@pytest.mark.parametrize('python,torch', [
    ((3,10),'2.12.0+cu128'),((3,12),'2.11.0+cu128'),((3,10),'2.11.0+cu126'),
    ((3,10),'2.11.0+cu130'),((3,12),'2.12.0+cu128'),((3,13),'2.12.0+cpu'),
    ((3,10),'2.11.1+cu128'),((3,10),'2.11.0+rocm7.2'),
])
def test_runtime_rejects_mixed_or_unreviewed_profile(python,torch):
    assert profiles.profile_for_stack(python,torch) is None
    with pytest.raises(ValueError,match='Unsupported KAI dependency stack'):
        profiles.profile_for_runtime(python_version=python,torch_version=torch)


def test_explicit_profile_backend_selection_preserves_compatible_driver_and_nvcc():
    primary, legacy = profiles.PROFILES['primary'], profiles.PROFILES['legacy']
    assert setup.select_backend((13,0),(12,8),primary) == 'cu126'
    assert setup.select_backend((13,0),None,primary) == 'cu130'
    assert setup.select_backend((13,0),None,legacy) == 'cu128'
    with pytest.raises(ValueError,match='cannot support the legacy profile'):
        setup.select_backend((12,6),None,legacy)
    with pytest.raises(ValueError,match='not supported by --profile legacy'):
        setup.select_backend((13,0),None,legacy,'cu130')


def test_clean_env_prevents_image_bytecode_and_pip_destination_overrides(monkeypatch):
    for name in ('PYTHONPATH','PYTHONHOME','PIP_TARGET','PIP_PREFIX','PIP_USER','PIP_CONSTRAINT'):
        monkeypatch.setenv(name,'fixture')
    env=setup.clean_env()
    assert not set(('PYTHONPATH','PYTHONHOME','PIP_TARGET','PIP_PREFIX','PIP_USER','PIP_CONSTRAINT')) & env.keys()
    assert env['PYTHONDONTWRITEBYTECODE']=='1' and env['PIP_REQUIRE_VIRTUALENV']=='1'
