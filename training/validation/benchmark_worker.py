"""Subprocess worker: export a KAI checkpoint, then invoke lm-evaluation-harness."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--tasks', required=True)
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--num-fewshot', type=int, default=0)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args(argv)
    from .benchmark import export_hf_checkpoint

    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='kai-benchmark-hf-') as temporary:
        model_path = export_hf_checkpoint(args.checkpoint, Path(temporary) / 'hf')
        command = [sys.executable, '-m', 'lm_eval', '--model', 'hf',
                   '--model_args', f'pretrained={model_path},dtype=bfloat16',
                   '--tasks', args.tasks, '--batch_size', str(args.batch_size),
                   '--num_fewshot', str(args.num_fewshot), '--output_path', str(args.output)]
        if args.device == 'cpu':
            command.extend(['--device', 'cpu'])
        return subprocess.call(command, env=dict(os.environ))


if __name__ == '__main__':
    raise SystemExit(main())
