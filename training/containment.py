"""Measure normalized paragraph containment and choose conservative book-level actions."""
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from hashlib import sha256
import re
import unicodedata


MIN_SHARED = 3
MIN_COVERAGE = 0.20
LONG_RUN_CHARS = 1500


def fingerprint(line):
    return re.sub(r'[\W_]+', '', unicodedata.normalize('NFKC', line).casefold())


def text_signature(text):
    return signature(map(fingerprint, text.splitlines()))


def related(match):
    return (match['shared_chars'] * 2 >= match['shorter_chars']
            or match['run_chars'] >= LONG_RUN_CHARS)


def signature(normalized_lines):
    """Keep paragraph order and character weights, without retaining prose."""
    return tuple((sha256(line.encode('utf-8')).digest()[:16], len(line))
                 for line in normalized_lines)


class ContainmentIndex:
    """Compare each new document only with documents sharing paragraph fingerprints."""

    def __init__(self):
        self.postings = defaultdict(list)
        self.documents = {}
        self.matches = []

    def add(self, doc_id, keys):
        size = sum(length for _, length in keys)
        if not size:
            return
        # A repeated line in one document can only match as many times as it
        # occurs in the other. Never multiply the two occurrence counts.
        shared_chars = Counter()
        shared_lines = Counter()
        distinct = Counter()
        for key, count in Counter(keys).items():
            _, length = key
            if not length:
                continue
            postings = self.postings[key]
            for other, occurrences in postings:
                common = min(count, occurrences)
                shared_chars[other] += common * length
                shared_lines[other] += common
                distinct[other] += 1
            postings.append((doc_id, count))

        self.documents[doc_id] = size, keys
        for other, chars in shared_chars.items():
            other_size, other_keys = self.documents[other]
            coverage = chars / min(size, other_size)
            if coverage < MIN_COVERAGE and chars < LONG_RUN_CHARS:
                continue
            identical = keys == other_keys
            if not identical and distinct[other] < MIN_SHARED and chars < LONG_RUN_CHARS:
                continue
            # Resolve ties independently of traversal order. Report positions
            # in the cleaned JSONL, where removed lines no longer count.
            short, long = (doc_id, other) if (size, doc_id) < (other_size, other) else (other, doc_id)
            short_size, a = self.documents[short]
            long_size, b = self.documents[long]
            if identical:
                i, j, run = 0, 0, len(a)
            else:
                blocks = SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks()
                i, j, run = max(blocks, key=lambda block: block.size)
            run_chars = (short_size if identical else
                         max(sum(length for _, length in a[start:start+n]) for start, _, n in blocks))
            if (not identical and run_chars < LONG_RUN_CHARS
                    and (coverage < MIN_COVERAGE or distinct[other] < MIN_SHARED)):
                continue
            self.matches.append(dict(
                shorter=short, longer=long, identical=identical,
                shorter_chars=short_size, longer_chars=long_size,
                shared_chars=chars, shared_paragraphs=shared_lines[other], run_chars=run_chars,
                shorter_coverage=round(coverage, 6), longer_coverage=round(chars / long_size, 6),
                longest_run=dict(paragraphs=run, shorter_start=i + 1, longer_start=j + 1)))

    def report(self):
        matches = sorted(self.matches, key=lambda m: (-m['shorter_coverage'], m['shorter'], m['longer']))
        return dict(min_coverage=MIN_COVERAGE, min_distinct_paragraphs=MIN_SHARED,
                    long_run_chars=LONG_RUN_CHARS,
                    pairs=len(matches), matches=matches)


def exclusions(index, metadata, threshold):
    """Only a retained document may displace a direct match, never an unverified chain."""
    edges = defaultdict(list)
    for m in index.matches:
        small, large = m['shorter'], m['longer']
        if m['identical']:
            reason = 'identical'
        elif (m['shared_chars'] / m['shorter_chars'] >= threshold
              and m['run_chars'] >= max(100, m['shorter_chars'] * .5)):
            reason = 'edition' if m['shared_chars'] / m['longer_chars'] >= threshold else 'contained'
        else:
            continue
        edges[large].append((small, reason))
        if reason != 'contained':
            edges[small].append((large, reason))

    def rank(doc):
        # Prefer clean text, then more complete coverage, then a stable ID.
        return metadata[doc]['replacement_chars'], -index.documents[doc][0], doc

    excluded = {}
    for keeper in sorted(edges, key=rank):
        if keeper in excluded:
            continue
        for doc, reason in edges[keeper]:
            if doc not in excluded and rank(keeper) < rank(doc):
                excluded[doc] = dict(reason=reason, kept=keeper, **metadata[doc],
                                     kept_sha256=metadata[keeper]['sha256'])
    return excluded
