"""Clean raw book TXT into CPT documents: strip reader chrome and page noise, keep the prose."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import unicodedata

from .prepare_sft import CONTROL, PRIVATE, file_hash
from .zh_tw import HAN, SIMPLIFIED

# Ebook reader chrome seen in this source. Matched against the whole line, so prose
# that merely mentions 目錄 or 封面 is untouched.
UI = re.compile(r'^(?:閱讀方向|輕觸顯示\s*/\s*隱藏工具列|封面|封底|書封|目錄|目次|版權|'
                r'結束|章節\s*\d+|全文\s*\d+\s*%?|取消|確定|上一頁|下一頁|'
                r'返回(?:\s*(?:NaN|\d+(?:\.\d+)?)\s*%?)?)$')
PAGE = re.compile(r'(?:本章)?第\s*[\d\-]+\s*頁(?:\s*/\s*\d+\s*頁)?')
PERCENT = re.compile(r'^\d+(?:\.\d+)?\s*%$')
NUMERIC = re.compile(r'^[\d\s.,:\-–—/]+$')
FOOTNOTE = re.compile(r'\[\d{1,3}\]')
LINK = re.compile(r'https?://|www\.|\S+@\S+\.\S+')
# Front and back matter: credits, ISBN, rights notices. Short only, because a novel may
# legitimately mention a publisher or quote a license inside a paragraph.
RIGHTS = re.compile(r'©|Ⓒ|copyright|all rights reserved|版權所有|著作權所有|有著作權|'
                    r'侵害必究|侵權必究|翻印必究|ISBN|ＩＳＢＮ|出版品預行編目', re.I)
CREDITS = re.compile(r'^(?:出版者|發行者|發行所|出版社|出版|定價|售價|特價|印刷|排版|裝訂|初版|再版|'
                     r'總編輯|責任編輯|主編|譯者簡介|作者簡介|讀者服務|客服|劃撥|郵政帳號|'
                     r'國家圖書館)(?:[：: ].*)?$')
SHORT = 80


def clean_line(raw, min_ratio=0.3):
    """Normalise one paragraph, or say why it is dropped."""
    line = unicodedata.normalize('NFC', raw).replace('\u3000', ' ').strip()
    line = re.sub(r'[ \t]+', ' ', line)
    line = FOOTNOTE.sub('', line).strip()
    if not line:
        return '', 'blank'
    if UI.fullmatch(line) or PERCENT.fullmatch(line) or NUMERIC.fullmatch(line) :
        return '', 'reader_ui'
    if PAGE.fullmatch(line) or PAGE.search(line):
        return '', 'page_marker'
    if LINK.search(line):
        return '', 'url_or_contact'
    if CONTROL.search(line):
        return '', 'control_token'
    if PRIVATE.search(line):
        return '', 'possible_private_data'
    if len(line) < SHORT and (RIGHTS.search(line) or CREDITS.match(line)):
        return '', 'rights_or_publisher'
    han = len(HAN.findall(line))
    # A short quoted reply like 「對。」 is prose; a bare …… or 結束 is not. Long lines still
    # have to clear the ratio, so a mostly-Latin paragraph cannot ride on one quote mark.
    dialogue = ('「' in line or '」' in line) and len(line) < 30
    if han < (1 if dialogue else 2):
        return '', 'insufficient_han'
    if not dialogue and han < len(line) * min_ratio:
        return '', 'low_han_ratio'
    if not SIMPLIFIED.isdisjoint(line):
        return '', 'simplified_text'
    return line, 'accepted'


def fingerprint(line):
    return re.sub(r'[\W_]+', '', unicodedata.normalize('NFKC', line).casefold())


def document(path, *, min_ratio=0.3, dedup_min=45, min_paragraphs=3):
    """Read one file into a single document, reporting every paragraph it dropped."""
    counters, seen, kept = Counter(), set(), []
    text = path.read_text(encoding='utf-8', errors='replace')
    for raw in text.splitlines():
        line, reason = clean_line(raw, min_ratio)
        if line:
            key = fingerprint(line)
            if len(line) >= dedup_min and key in seen:
                reason = 'duplicate_paragraph'
            else:
                seen.add(key)
                kept.append(line)
        counters[reason] += 1
    if len(kept) < min_paragraphs:
        return '', counters, 'too_few_paragraphs'
    return '\n'.join(kept), counters, 'accepted'


def estimate_tokens(text):
    return round(len(HAN.findall(text)) / 1.5)


def build(input_dir, output, *, min_ratio=0.3, dedup_min=45, min_paragraphs=3):
    input_dir, output = Path(input_dir), Path(output)
    if not input_dir.is_dir():
        raise FileNotFoundError(f'No such input directory: {input_dir}')
    if output.exists() or output.is_symlink():
        raise FileExistsError(f'Choose a new output file: {output}')
    sources = sorted(p for p in input_dir.rglob('*.txt') if p.is_file())
    if not sources:
        raise ValueError(f'No .txt files under {input_dir}')
    clash = sorted({p.stem for p in sources if sum(q.stem == p.stem for q in sources) > 1})
    if clash:
        raise ValueError(f'Duplicate book names, rename one: {clash}')
    output.parent.mkdir(parents=True, exist_ok=True)
    totals, rows, dropped = Counter(), Counter(), []
    with output.open('x', encoding='utf-8') as dest:
        for path in sources:
            text, counters, verdict = document(path, min_ratio=min_ratio, dedup_min=dedup_min,
                                               min_paragraphs=min_paragraphs)
            totals.update(counters)
            totals[verdict] += 1
            if verdict != 'accepted':
                dropped.append(dict(file=path.name, reason=verdict, **dict(counters)))
                continue
            # One book is one family, so the validation split cannot share a source with train.
            row = dict(doc_id=path.stem, family_id=path.stem,
                       source=str(path.relative_to(input_dir)),
                       paragraphs=text.count('\n') + 1, chars=len(text),
                       tokens=estimate_tokens(text), text=text)
            dest.write(json.dumps(row, ensure_ascii=False) + '\n')
            rows[verdict] += 1
    report = dict(input=str(input_dir), output=str(output), files=len(sources),
                  documents=rows['accepted'], dropped=dropped,
                  reasons={k: v for k, v in sorted(totals.items())},
                  chars=sum(json.loads(line)['chars'] for line in output.read_text(encoding='utf-8').splitlines()),
                  tokens=sum(json.loads(line)['tokens'] for line in output.read_text(encoding='utf-8').splitlines()),
                  output_sha256=file_hash(output))
    return report


def verify(path, *, min_ratio=0.3):
    """Re-check a produced file: no reader chrome may survive and no document may be empty."""
    path, seen, paragraphs = Path(path), set(), 0
    for line in path.read_text(encoding='utf-8').splitlines():
        row = json.loads(line)
        if set(row) != {'doc_id', 'family_id', 'source', 'paragraphs', 'chars', 'tokens', 'text'}:
            raise ValueError('Unexpected JSONL fields')
        if row['doc_id'] != row['family_id'] or row['doc_id'] in seen:
            raise ValueError(f'Duplicate or unbound document: {row["doc_id"]}')
        seen.add(row['doc_id'])
        for raw in row['text'].splitlines():
            cleaned, reason = clean_line(raw, min_ratio)
            if cleaned != raw:
                raise ValueError(f'Dirty paragraph survived in {row["doc_id"]}: {reason}')
            paragraphs += 1
        if not row['text'].strip() or row['tokens'] <= 0:
            raise ValueError(f'Empty document: {row["doc_id"]}')
    return dict(documents=len(seen), paragraphs=paragraphs)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, default=Path('data/zh-tw/raw'),
                   help='folder of raw .txt books')
    p.add_argument('--output', type=Path, help='new JSONL file to write')
    p.add_argument('--manifest', type=Path, help='optional path for the JSON manifest')
    p.add_argument('--min-han-ratio', type=float, default=0.3,
                   help='drop a paragraph when fewer than this share of its characters are Han')
    p.add_argument('--dedup-min', type=int, default=45,
                   help='drop exact repeats of paragraphs at least this long (page overlap)')
    p.add_argument('--min-paragraphs', type=int, default=3)
    p.add_argument('--check', action='store_true', help='verify an existing output instead of building')
    args = p.parse_args(argv)
    try:
        if args.check:
            if not args.output:
                p.error('--check needs --output')
            result = verify(args.output, min_ratio=args.min_han_ratio)
            print(json.dumps(result, ensure_ascii=False))
            return result
        if not args.output:
            p.error('--output is required')
        report = build(args.input, args.output, min_ratio=args.min_han_ratio,
                       dedup_min=args.dedup_min, min_paragraphs=args.min_paragraphs)
    except (ValueError, FileNotFoundError) as exc:
        p.error(str(exc))
    if args.manifest:
        args.manifest.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: report[k] for k in ('files', 'documents', 'chars', 'tokens', 'reasons')},
                     ensure_ascii=False))
    if report['dropped']:
        print(f"dropped {len(report['dropped'])} files:")
        for item in report['dropped']:
            print(f"  {item['file']}: {item['reason']}")
    return report


if __name__ == '__main__':
    main()
