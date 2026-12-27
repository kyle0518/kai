"""Fast offline checks for documentation navigation and import direction."""
import ast
from importlib.util import resolve_name
from pathlib import Path
import re
import unittest
from urllib.parse import unquote, urlsplit


ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / 'docs'


def prose(path):
    """Ignore fenced examples when looking for headings and links."""
    return re.sub(r'^ *```.*?^ *``` *$', '', path.read_text(encoding='utf-8'), flags=re.M | re.S)


def anchors(text):
    result = set(re.findall(r'<a\s+(?:id|name)="([^"]+)"', text))
    for title in re.findall(r'^#{1,6}\s+(.+)$', text, flags=re.M):
        title = re.sub(r'\[([^]]+)\]\([^)]+\)', r'\1', title)
        result.add(re.sub(r'[^\w -]', '', title.lower()).strip().replace(' ', '-'))
    return result


def imports(path):
    package = '.'.join(path.relative_to(ROOT).parent.parts)
    for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
        if isinstance(node, ast.Import):
            yield from (i.name for i in node.names)
        elif isinstance(node, ast.ImportFrom):
            module = resolve_name('.' * node.level + (node.module or ''), package)
            yield module
            yield from (f'{module}.{i.name}' for i in node.names)


class RepositoryLayoutTests(unittest.TestCase):
    def test_local_markdown_targets_and_index(self):
        pages = {p: prose(p) for p in [*ROOT.glob('*.md'), *DOCS.rglob('*.md')]}
        ids = {p: anchors(text) for p, text in pages.items()}
        indexed = set()
        errors = []
        for source, text in pages.items():
            for link in re.findall(r'\]\(([^\s)]+)\)', text):
                url = urlsplit(link)
                if url.scheme or url.netloc:
                    continue
                target = (source.parent / unquote(url.path)).resolve() if url.path else source
                if source == DOCS / 'README.md':
                    indexed.add(target)
                if (not target.is_relative_to(ROOT) or not target.exists()
                        or target in ids and url.fragment and unquote(url.fragment) not in ids[target]):
                    errors.append(f'{source.relative_to(ROOT)} -> {link}')
        self.assertFalse(errors, '\n'.join(errors))
        missing = set(DOCS.rglob('*.md')) - indexed - {DOCS / 'README.md'}
        self.assertFalse(missing, f'Link these pages from docs/README.md: {missing}')

    def test_package_dependencies(self):
        # The GDN capability check reads version pins from training.gpu_kernels.
        for folder, forbidden in [
            ('kai_model', ('training', 'sft_studio', 'evaluation')),
            ('training/engine', ('training.cli', 'training.train', 'training.plan_training', 'training.planning')),
            ('training/planning', ('training.cli', 'training.train', 'training.plan_training')),
            ('training/verification', ('training.cli', 'training.train', 'training.plan_training',
                                       'training.plan_benchmark', 'training.verify')),
            ('training/benchmarking', ('training.cli', 'training.train', 'training.plan_training',
                                       'training.plan_benchmark', 'training.verify', 'training.verification')),
        ]:
            for path in (ROOT / folder).rglob('*.py'):
                for module in imports(path):
                    if path.name == 'varlen_gdn.py' and module.split('.')[:2] == ['training', 'gpu_kernels']:
                        continue
                    for prefix in forbidden:
                        self.assertFalse(module == prefix or module.startswith(prefix + '.'),
                                         f'{path.relative_to(ROOT)} imports {module}')
