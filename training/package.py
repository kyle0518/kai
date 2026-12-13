"""Verify and package the local dataset for offline use. Does not upload it."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

from .prepare import OUTPUT, checksum, verify


def package(folder):
    verify(folder)
    meta = json.loads((folder / 'manifest.json').read_text())
    target = folder.parent / (folder.name + '.zip')
    if target.exists():
        raise FileExistsError(target)
    with TemporaryDirectory(dir=folder.parent) as temp:
        part = Path(temp) / 'dataset.zip'
        with ZipFile(part, 'x', compression=ZIP_DEFLATED, compresslevel=3) as z:
            for name in ['manifest.json', *sorted(meta['files'])]:
                z.write(folder / name, name)
        with ZipFile(part) as z:
            if z.testzip() is not None:
                raise ValueError('Corrupt archive')
        target.hardlink_to(part)
    print(f'{target}  {target.stat().st_size} bytes  SHA256 {checksum(target)}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path, nargs='?', default=OUTPUT)
    package(parser.parse_args().folder.resolve())
