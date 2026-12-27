"""Write complete, private reports without replacing an existing file."""
import json
import os
from tempfile import NamedTemporaryFile

from .secrets import external_path


def write_report(path, rows, *, max_bytes=None):
    path = external_path(path, 'Report')
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, mode='w', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + '\n')
            if max_bytes is not None and stream.tell() > max_bytes:
                raise ValueError('Expanded file exceeds the input size limit. Use a smaller card or fewer tasks')
        stream.flush()
        os.fsync(stream.fileno())
        os.link(stream.name, path)
