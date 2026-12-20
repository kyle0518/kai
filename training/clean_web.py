"""Feed verified original wiki text to the cross-corpus paragraph deduplicator."""
from .fetch_web import RAW, inventory, digest
from .prepare import OUTPUT
import json
import subprocess
import pyarrow.parquet as pq


def main():
    info = json.loads((OUTPUT/'manifest.json').read_text())
    files = []
    for name, expected in inventory().items():
        if digest(RAW/name) != expected:
            raise ValueError(name)
        files.append(RAW/name)
    with subprocess.Popen(['training/web_filter/target/release/lai-filter', *files],
                          stdin=subprocess.PIPE) as proc:
        for name in ['train.parquet', 'validation.parquet']:
            if digest(OUTPUT/name) != info['files'][name]:
                raise ValueError(name)
            for batch in pq.ParquetFile(OUTPUT/name).iter_batches(batch_size=512, columns=['text']):
                proc.stdin.write(('\n'.join(batch.column(0).to_pylist())+'\n').encode())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError('Filtering failed')


if __name__ == '__main__':
    main()
