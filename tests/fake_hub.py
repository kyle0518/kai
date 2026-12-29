"""In-memory atomic private Hub; no auth, network, or real user data."""
import hashlib
from pathlib import Path
from types import SimpleNamespace


class Hub:
    EMPTY = '0' * 40

    def __init__(self):
        self.calls = []
        self.source = None
        self.heads = {}
        self.revisions = {}
        self.fail_upload = False

    def private_api(self, repo, *, with_info=False):
        sha = self.heads.setdefault(repo, self.EMPTY)
        self.revisions.setdefault((repo, sha), {})
        return (self, SimpleNamespace(sha=sha, private=True)) if with_info else self

    def create_commit(self, *, repo_id, operations, parent_commit, repo_type, commit_message):
        assert repo_type == 'model'
        assert parent_commit == self.heads[repo_id]
        if self.fail_upload:
            raise ConnectionError('injected upload failure')
        snapshot = self.revisions[(repo_id, parent_commit)].copy()
        for operation in operations:
            path = operation.path_in_repo
            if not hasattr(operation, 'path_or_fileobj'):
                del snapshot[path]
                continue
            source = operation.path_or_fileobj
            if path.endswith('-checkpoint.pt'):
                self.source = Path(source)
                latest = path
            snapshot[path] = source if isinstance(source, bytes) else Path(source).read_bytes()
        revision = f'{len(self.calls) + 1:040x}'
        self.calls.append(dict(repo_id=repo_id, path_in_repo=latest, revision=revision,
                               operations=list(operations)))
        self.revisions[(repo_id, revision)] = snapshot
        self.heads[repo_id] = revision
        return SimpleNamespace(oid=revision)

    def get_paths_info(self, repo, paths, *, revision, repo_type):
        assert repo_type == 'model'
        snapshot = self.revisions[(repo, revision)]
        return [SimpleNamespace(path=path, size=len(snapshot[path]),
                                lfs=SimpleNamespace(sha256=hashlib.sha256(snapshot[path]).hexdigest()))
                for path in paths if path in snapshot]

    def download(self, cache, *, repo_id, filename, revision, repo_type, token):
        assert repo_type == 'model' and token is True
        snapshot = self.revisions[(repo_id, revision)]
        path = cache / repo_id / revision / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(snapshot[filename])
        return str(path)
