"""Causal document windows; no ChatML, no inter-document state, no in-RAM corpus copy."""
from array import array
import json
from tempfile import TemporaryFile

from .train import Example


def windows(tokens, limit):
    """One-token overlap supervises each next token once, even at block boundaries."""
    if limit < 2:
        raise ValueError('CPT needs at least two tokens per window')
    for start in range(0, len(tokens) - 1, limit - 1):
        yield tokens[start:start + limit]


class Corpus:
    """Index compact token blocks in a scratch file, not Python ints for the whole corpus."""
    def __init__(self, path, tokenizer, limit, *, cap=None):
        # ``cap`` remains accepted for internal compatibility; readers are complete.
        model_limit = getattr(tokenizer, 'model_max_length', limit)
        if limit > model_limit:
            raise ValueError(f'CPT window --max-length {limit} exceeds the tokenizer limit {model_limit}')
        self._data = TemporaryFile()
        self._offsets = array('Q', [0])
        self.supervised = self.longest = 0
        eod = tokenizer.convert_tokens_to_ids('<|endoftext|>')
        if not isinstance(eod, int) or tokenizer.convert_ids_to_tokens(eod) != '<|endoftext|>':
            raise ValueError('Missing Qwen document separator')
        with path.open(encoding='utf-8') as source:
            for line in source:
                text = json.loads(line)['text']
                # A raw document can exceed the model context. The model only
                # sees the windows below; do not truncate the document or warn here.
                tokens = tokenizer.encode(text, add_special_tokens=False, truncation=False, verbose=False)
                if not tokens or eod in tokens:
                    raise ValueError('Empty document or unexpected document separator')
                # Start each independent passage in a fresh sequence, not a chat template.
                # Supervise both its first token and the end-of-document marker.
                for block in windows([eod, *tokens, eod], limit):
                    array('I', block).tofile(self._data)
                    self._offsets.append(self._data.tell())
                    self.supervised += len(block) - 1
                    self.longest = max(self.longest, len(block))

    def __len__(self):
        return len(self._offsets) - 1

    def example_lengths(self):
        """Window lengths from byte offsets, without decoding token payloads."""
        itemsize = array('I').itemsize
        return tuple((self._offsets[i + 1] - self._offsets[i]) // itemsize
                     for i in range(len(self)))

    def supervised_lengths(self):
        """Supervised-target lengths from byte offsets, without decoding tokens."""
        return tuple(length - 1 for length in self.example_lengths())

    def __getitem__(self, i):
        if isinstance(i, slice):
            return [self[j] for j in range(*i.indices(len(self)))]
        if not 0 <= i < len(self):
            raise IndexError(i)
        start, end = self._offsets[i:i+2]
        self._data.seek(start)
        block = array('I')
        block.fromfile(self._data, (end - start) // block.itemsize)
        return Example([block[0]], block[1:].tolist())

    def close(self):
        self._data.close()


if __name__ == '__main__':
    from .train import main
    import sys
    main([*sys.argv[1:], '--stage', 'cpt'])
