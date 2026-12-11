# -*- coding: utf-8 -*-
"""The package as a whole: what importing it costs, which Python it is written for, and that the metadata,
the documentation and the code agree with each other."""
import ast
import io
import os
import re
import subprocess
import sys
import tokenize
import unittest

import helpers                      # noqa: F401  (first: it puts the source of this checkout on the import path)

import expost

ROOT = os.path.dirname(helpers.src_dir())
PKG = os.path.join(helpers.src_dir(), 'expost')


def sources():
    out = []
    for name in sorted(os.listdir(PKG)):
        if name.endswith('.py'):
            with io.open(os.path.join(PKG, name), encoding='utf-8') as f:
                out.append((name, f.read()))
    return out


def run_python(code):
    env = helpers.child_env()
    res = subprocess.run([sys.executable, '-c', code], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=180)
    return res.returncode, res.stdout.decode('utf-8', 'replace').strip(), res.stderr.decode('utf-8', 'replace').strip()


# ------------------------------------------------------------------------------------------------ Python 3.8
NEWER_METHODS = {'removeprefix': '3.9', 'removesuffix': '3.9', 'bit_count': '3.10', 'is_relative_to': '3.9',
                 'with_stem': '3.9'}                                         # methods: flagged on any object
NEWER_FUNCTIONS = {('math', 'lcm'): '3.9', ('math', 'nextafter'): '3.9', ('math', 'ulp'): '3.9', ('math', 'cbrt'): '3.11',
                   ('math', 'exp2'): '3.11', ('math', 'sumprod'): '3.12', ('functools', 'cache'): '3.9',
                   ('itertools', 'pairwise'): '3.10', ('itertools', 'batched'): '3.12', ('random', 'randbytes'): '3.9',
                   ('ast', 'unparse'): '3.9', ('asyncio', 'TaskGroup'): '3.11', ('contextlib', 'aclosing'): '3.10',
                   ('contextlib', 'chdir'): '3.11'}                          # module.function: numpy has its own cbrt
NEWER_MODULES = {'tomllib': '3.11', 'zoneinfo': '3.9', 'graphlib': '3.9'}
NEWER_IMPORTS = {('functools', 'cache'): '3.9', ('itertools', 'pairwise'): '3.10', ('itertools', 'batched'): '3.12',
                 ('typing', 'Annotated'): '3.9', ('typing', 'ParamSpec'): '3.10', ('typing', 'TypeAlias'): '3.10',
                 ('typing', 'Self'): '3.11', ('typing', 'Never'): '3.11', ('typing', 'override'): '3.12',
                 ('dataclasses', 'KW_ONLY'): '3.10', ('contextlib', 'aclosing'): '3.10', ('contextlib', 'chdir'): '3.11',
                 ('enum', 'StrEnum'): '3.11', ('math', 'lcm'): '3.9'}
BUILTIN_GENERICS = ('list', 'dict', 'tuple', 'set', 'frozenset', 'type')


def _dotted(node):
    while isinstance(node, ast.Attribute):
        node = node.value
    return isinstance(node, ast.Name)


def newer_than_38(text, name='<source>'):
    """What in this source needs a Python newer than 3.8: a list of findings, empty when there is none.

    ``ast.parse(..., feature_version=(3, 8))`` rejects ``match`` and ``except*`` but lets several other
    newer constructs through, so those are looked for here: parenthesised ``with`` items, decorators that
    are arbitrary expressions, starred subscripts, f-strings (whose grammar changed in 3.12; the package
    formats with ``%`` throughout) and a list of newer library names.
    """
    found = []
    try:
        ast.parse(text, filename=name, feature_version=(3, 8))
    except SyntaxError as exc:
        return ['%s:%s grammar: %s' % (name, exc.lineno, exc.msg)]
    tree = ast.parse(text, filename=name)
    for node in ast.walk(tree):
        where = '%s:%d' % (name, getattr(node, 'lineno', 0))
        if isinstance(node, ast.Attribute):
            owner = node.value.id if isinstance(node.value, ast.Name) else None
            if node.attr in NEWER_METHODS:
                found.append('%s uses .%s (Python %s)' % (where, node.attr, NEWER_METHODS[node.attr]))
            elif (owner, node.attr) in NEWER_FUNCTIONS:
                found.append('%s uses %s.%s (Python %s)' % (where, owner, node.attr, NEWER_FUNCTIONS[(owner, node.attr)]))
        elif isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split('.')[0] in NEWER_MODULES:
                    found.append('%s imports %s' % (where, a.name))
        elif isinstance(node, ast.ImportFrom):
            if (node.module or '').split('.')[0] in NEWER_MODULES:
                found.append('%s imports from %s' % (where, node.module))
            for a in node.names:
                if (node.module, a.name) in NEWER_IMPORTS:
                    found.append('%s imports %s.%s' % (where, node.module, a.name))
        elif isinstance(node, ast.Call):
            f = node.func
            if isinstance(f, ast.Name) and f.id == 'zip' and any(k.arg == 'strict' for k in node.keywords):
                found.append('%s uses zip(strict=...) (Python 3.10)' % where)
            if isinstance(f, ast.Name) and f.id == 'dataclass' and any(k.arg in ('slots', 'kw_only') for k in node.keywords):
                found.append('%s uses dataclass(slots/kw_only) (Python 3.10)' % where)
        elif isinstance(node, (ast.BinOp, ast.AugAssign)) and isinstance(node.op, ast.BitOr):
            sides = [node.left, node.right] if isinstance(node, ast.BinOp) else [node.value]
            for s in sides:
                if isinstance(s, (ast.Dict, ast.DictComp)) or (isinstance(s, ast.Call) and isinstance(s.func, ast.Name)
                                                              and s.func.id == 'dict'):
                    found.append('%s merges dicts with | (Python 3.9)' % where)
        elif isinstance(node, ast.Subscript):
            if isinstance(node.value, ast.Name) and node.value.id in BUILTIN_GENERICS:
                found.append('%s subscripts the builtin %s (Python 3.9)' % (where, node.value.id))
            inner = node.slice
            inner = getattr(inner, 'value', inner) if inner.__class__.__name__ == 'Index' else inner
            items = inner.elts if isinstance(inner, ast.Tuple) else [inner]
            if any(isinstance(e, ast.Starred) for e in items):
                found.append('%s unpacks inside a subscript (Python 3.11)' % where)
        elif isinstance(node, ast.JoinedStr):
            found.append('%s uses an f-string (the package formats with %%)' % where)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            for d in node.decorator_list:
                target = d.func if isinstance(d, ast.Call) else d
                if not _dotted(target):
                    found.append('%s:%d has a decorator that is not a dotted name (Python 3.9)' % (name, d.lineno))
    # ``with (a as b, c as d):`` leaves no trace in the tree, so read the tokens
    toks = [t for t in tokenize.generate_tokens(io.StringIO(text).readline)
            if t.type not in (tokenize.NL, tokenize.COMMENT, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT)]
    for i, t in enumerate(toks[:-1]):
        if t.type == tokenize.NAME and t.string == 'with' and toks[i + 1].string == '(':
            depth, j, has_as = 0, i + 1, False
            while j < len(toks):
                s = toks[j].string
                if s in '([{' and toks[j].type == tokenize.OP:
                    depth += 1
                elif s in ')]}' and toks[j].type == tokenize.OP:
                    depth -= 1
                    if depth == 0:
                        break
                elif s == 'as' and depth == 1 and toks[j].type == tokenize.NAME:
                    has_as = True
                j += 1
            if has_as and j + 1 < len(toks) and toks[j + 1].string == ':':
                found.append('%s:%d parenthesises its with items (Python 3.10)' % (name, t.start[0]))
    return found


class TestImport(unittest.TestCase):
    def test_import_is_light(self):
        """Statistics, tables and the recommender must work without loading matplotlib, scipy or pandas."""
        code, out, err = run_python(
            "import sys, expost\n"
            "seen = []\n"
            "def check(step):\n"
            "    seen.extend('%s after %s' % (m, step) for m in ('matplotlib', 'scipy', 'pandas') if m in sys.modules)\n"
            "check('import')\n"
            "r = expost.ttest_paired([1.0, 2.0, 3.5, 4.0], [0.5, 1.0, 2.0, 3.5]); check('a test')\n"
            "R = expost.load({'A': [1.0, 2.0, 3.0], 'B': [2.0, 3.0, 4.5]}, higher_is_better=True); check('load')\n"
            "c = expost.compare(R, reference='A'); check('compare')\n"
            "t = expost.table(R, reference='A').to_latex(); check('table')\n"
            "s = str(expost.recommend(R)); check('recommend')\n"
            "p = expost.palette_table(); v = expost.venue_table(); check('listing palettes and venues')\n"
            "k = expost.check_palette(['#B2182B', '#2166AC']); check('checking a palette')\n"
            "print('; '.join(seen) or 'none')\n")
        self.assertEqual((code, out), (0, 'none'), err)

    def test_plotting_names_load_on_first_use(self):
        code, out, err = run_python(
            "import sys, expost\n"
            "before = 'matplotlib' in sys.modules\n"
            "import matplotlib; matplotlib.use('Agg')\n"
            "ax = expost.bar({'A': [1.0, 2.0, 3.0], 'B': [2.0, 3.0, 4.5]})\n"
            "print(before, type(ax).__name__ != '', sorted(n for n in ('use', 'bar', 'facet') if n in dir(expost)))\n")
        self.assertEqual((code, out), (0, "False True ['bar', 'facet', 'use']"), err)

    def test_one_theme_whichever_way_it_is_reached(self):
        """The settings live in one object; the recommender reads the same one that use() changes."""
        import matplotlib
        matplotlib.use('Agg')
        from expost import _theme, style
        self.assertIs(style.theme(), _theme.theme())
        self.assertIs(style._THEME, _theme._THEME)
        self.assertIs(expost.theme(), _theme._THEME)
        self.assertIs(style._is_ours, _theme._is_ours)

    def test_everything_in_all_exists(self):
        import matplotlib
        matplotlib.use('Agg')
        for name in expost.__all__:
            self.assertTrue(hasattr(expost, name), name)
        self.assertEqual(len(expost.__all__), len(set(expost.__all__)))
        with self.assertRaises(AttributeError):
            expost.no_such_thing
        self.assertIs(expost.table, expost.make_table)
        self.assertEqual(expost.plots.__name__, 'expost.plots')

    def test_every_module_imports_alone(self):
        mods = [name[:-3] for name, _ in sources() if name not in ('__main__.py', '__init__.py')]
        for m in mods:
            code, out, err = run_python("import matplotlib\nmatplotlib.use('Agg')\nimport expost.%s\nprint('ok')\n" % m)
            self.assertEqual((code, out), (0, 'ok'), '%s: %s' % (m, err))


class TestWrittenForPython38(unittest.TestCase):
    """The code targets the Python 3.8 grammar and standard library. Only the installed Python actually runs
    it, so these checks read the source instead."""

    def test_sources(self):
        found = []
        for name, text in sources():
            found.extend(newer_than_38(text, name))
        self.assertEqual(found, [])

    def test_future_annotations_everywhere(self):
        for name, text in sources():
            self.assertIn('from __future__ import annotations', text, name)

    def test_the_checker_catches_what_it_should(self):
        """A check that cannot fail is no check: feed it code that needs a newer Python."""
        bad = {
            'match': 'match x:\n    case 1:\n        pass\n',
            'except star': 'try:\n    pass\nexcept* ValueError:\n    pass\n',
            'parenthesised with': 'with (open("a") as f, open("b") as g):\n    pass\n',
            'parenthesised with over lines': 'with (\n    open("a") as f,\n    open("b") as g,\n):\n    pass\n',
            'decorator expression': '@registry["x"]\ndef f():\n    pass\n',
            'starred subscript': 'a[*b]\n',
            'f-string': 'x = 1\ny = f"{x}"\n',
            'removeprefix': 'x = "abc".removeprefix("a")\n',
            'dict union': 'x = {"a": 1} | {"b": 2}\n',
            'dict union in place': 'x = {}\nx |= {"b": 2}\n',
            'zip strict': 'z = zip([1], [2], strict=True)\n',
            'builtin generic': 'x = list[int]\n',
            'functools.cache': 'from functools import cache\n',
            'tomllib': 'import tomllib\n',
            'math.lcm': 'import math\nx = math.lcm(2, 3)\n',
        }
        for what, src in bad.items():
            try:
                ast.parse(src)
            except SyntaxError:
                continue                                                     # this Python is older than the construct
            self.assertTrue(newer_than_38(src), what)
        fine = ('with open("a") as f, open("b") as g:\n    pass\n', 'with (yield_ctx()):\n    pass\n',
                '@a.b.c(1)\ndef f():\n    pass\n', 'x = a[1, 2]\nprint(*x)\n', 'x = {1} | {2}\nif (n := 3) > 2:\n    pass\n',
                'def f(a, /, b):\n    return "%s" % a\n', 'from typing import List\nx: List[int] = []\n',
                'import numpy as np\nimport os\nx = np.cbrt(8.0)\ny = os.readlink\n')
        for src in fine:
            self.assertEqual(newer_than_38(src), [], src)


class TestSourceHygiene(unittest.TestCase):
    def test_files_are_plain_utf8(self):
        """No byte-order mark, Unix line ends, a final newline, no tabs, no trailing blanks, lines that fit."""
        folders = [PKG, os.path.join(ROOT, 'tests'), os.path.join(ROOT, 'examples')]
        files = [os.path.join(ROOT, n) for n in ('pyproject.toml', 'README.md', 'README.zh-CN.md', 'CHANGELOG.md', 'LICENSE')]
        for folder in folders:
            files += [os.path.join(folder, n) for n in sorted(os.listdir(folder)) if n.endswith('.py')]
        self.assertGreater(len(files), 25)
        for path in files:
            with open(path, 'rb') as f:
                raw = f.read()
            name = os.path.relpath(path, ROOT)
            self.assertFalse(raw.startswith(b'\xef\xbb\xbf'), '%s starts with a byte-order mark' % name)
            self.assertNotIn(b'\r', raw, '%s has Windows line ends' % name)
            self.assertTrue(raw.endswith(b'\n') and not raw.endswith(b'\n\n'), '%s must end with one newline' % name)
            text = raw.decode('utf-8')
            if path.endswith('.py'):
                self.assertNotIn('\t', text, '%s contains a tab' % name)
                for i, line in enumerate(text.split('\n'), 1):
                    self.assertEqual(line, line.rstrip(), '%s:%d ends with blanks' % (name, i))
                    self.assertLessEqual(len(line), 132, '%s:%d is %d characters long' % (name, i, len(line)))


class TestMetadata(unittest.TestCase):
    def read(self, name):
        with io.open(os.path.join(ROOT, name), encoding='utf-8') as f:
            return f.read()

    def test_version_is_the_same_everywhere(self):
        toml = self.read('pyproject.toml')
        self.assertEqual(re.search(r'(?m)^version\s*=\s*"([^"]+)"', toml).group(1), expost.__version__)
        self.assertIn('## %s' % expost.__version__, self.read('CHANGELOG.md'))
        self.assertRegex(expost.__version__, r'^\d+\.\d+\.\d+$')

    def test_declared_requirements(self):
        toml = self.read('pyproject.toml')
        self.assertIn('requires-python = ">=3.8"', toml)
        deps = re.search(r'(?ms)^dependencies\s*=\s*\[(.*?)\]', toml).group(1)
        self.assertEqual(sorted(re.findall(r'"([A-Za-z0-9_.-]+)', deps)), ['matplotlib', 'numpy'])   # nothing else is required
        self.assertIn('expost = "expost.cli:main"', toml)
        self.assertTrue(os.path.exists(os.path.join(ROOT, 'LICENSE')))

    def test_required_imports_only(self):
        """Outside the standard library the package imports only numpy and matplotlib (with cycler, which
        matplotlib brings) at module level; scipy and pandas appear inside functions alone, where they are
        optional. The modules behind statistics, tables and the recommender do not import matplotlib."""
        standard = set(sys.builtin_module_names) | set(getattr(sys, 'stdlib_module_names', ())) | {
            '__future__', 'argparse', 'bisect', 'collections', 'contextlib', 'copy', 'csv', 'dataclasses', 'datetime',
            'difflib', 'fractions', 'functools', 'html', 'importlib', 'inspect', 'io', 'itertools', 'json', 'logging',
            'math', 'numbers', 'operator', 'os', 'pathlib', 'random', 're', 'shutil', 'statistics', 'string', 'sys',
            'tempfile', 'textwrap', 'time', 'types', 'typing', 'unicodedata', 'warnings'}
        top = {}
        for name, text in sources():
            for node in ast.parse(text).body:                                # module level only
                mods = []
                if isinstance(node, ast.Import):
                    mods = [a.name.split('.')[0] for a in node.names]
                elif isinstance(node, ast.ImportFrom) and node.level == 0:
                    mods = [(node.module or '').split('.')[0]]
                for m in mods:
                    if m not in standard:
                        top.setdefault(m, set()).add(name)
        self.assertEqual(sorted(top), ['cycler', 'matplotlib', 'numpy'], top)
        drawing = {'style.py', 'plots.py', '_draw.py'}
        self.assertEqual(top['matplotlib'] | top['cycler'], drawing)
        anywhere = set()
        for name, text in sources():
            for node in ast.walk(ast.parse(text)):
                if isinstance(node, ast.Import):
                    anywhere.update(a.name.split('.')[0] for a in node.names)
                elif isinstance(node, ast.ImportFrom) and node.level == 0:
                    anywhere.add((node.module or '').split('.')[0])
        self.assertEqual(sorted(anywhere - standard), ['cycler', 'matplotlib', 'numpy', 'pandas', 'scipy'])


class TestDocumentation(unittest.TestCase):
    """Every name and option that the READMEs mention exists, and their code runs."""

    def read(self, name):
        with io.open(os.path.join(ROOT, name), encoding='utf-8') as f:
            return f.read()

    def blocks(self, name):
        return re.findall(r'(?ms)^```python\n(.*?)^```', self.read(name))

    def test_names_in_the_readmes_exist(self):
        import matplotlib
        matplotlib.use('Agg')
        for name in ('README.md', 'README.zh-CN.md'):
            text = self.read(name)
            used = set(re.findall(r'\bexpost\.([A-Za-z_][A-Za-z0-9_]*)', text))
            self.assertGreater(len(used), 25, name)
            for attr in sorted(used):
                self.assertTrue(hasattr(expost, attr), '%s mentions expost.%s' % (name, attr))

    def test_palettes_venues_and_kinds_in_the_readmes_exist(self):
        import matplotlib
        matplotlib.use('Agg')
        for name in ('README.md', 'README.zh-CN.md'):
            text = self.read(name)
            own = set(re.findall(r'register_(?:palette|venue)\("([^"]+)"', text))   # names the README registers itself
            for pal in set(re.findall(r'palette="([^"]+)"', text)) - own:
                expost.get_palette(pal)
            for venue in set(re.findall(r'venue="([^"]+)"', text)) - own:
                expost.get_venue(venue)
            for kind in set(re.findall(r'kind="([^"]+)"', text)):
                self.assertIn(kind.split(':')[-1], expost.KINDS, kind)
            listed = set(re.findall(r'`([a-z0-9-]+)`', text))
            self.assertTrue(set(expost.list_palettes()) <= listed, sorted(set(expost.list_palettes()) - listed))
            self.assertTrue(set(expost.list_venues()) <= listed, sorted(set(expost.list_venues()) - listed))

    def test_links_in_the_readmes_lead_somewhere(self):
        """Pictures and files that the READMEs point to exist, and links within the page hit a heading."""
        for name in ('README.md', 'README.zh-CN.md'):
            text = self.read(name)
            prose = re.sub(r'(?ms)^```.*?^```', '', text)                    # code blocks hold no links
            targets = set(re.findall(r'src="([^"]+)"', prose)) | set(re.findall(r'\]\(([^)#\s]+)\)', prose))
            local = sorted(t for t in targets if not t.startswith(('http://', 'https://')))
            self.assertGreater(len(local), 15, name)
            for t in local:
                self.assertTrue(os.path.exists(os.path.join(ROOT, t)), '%s points to %s' % (name, t))
            slugs = set()
            for title in re.findall(r'(?m)^#{1,6} +(.+?) *$', prose):
                slugs.add(re.sub(r'[^\w\- ]', '', title.lower()).replace(' ', '-'))    # how GitHub names its anchors
            anchors = set(re.findall(r'\]\(#([^)]+)\)', prose))
            self.assertGreater(len(anchors), 10, name)
            self.assertEqual(sorted(anchors - slugs), [], name)

    def test_both_readmes_carry_the_same_code(self):
        en, zh = self.blocks('README.md'), self.blocks('README.zh-CN.md')
        self.assertGreater(len(en), 8)
        self.assertEqual(len(en), len(zh))

        def code(block):
            return [re.sub(r'\s*#.*$', '', l).rstrip() for l in block.splitlines()
                    if l.strip() and not l.strip().startswith('#')]
        for a, b in zip(en, zh):
            self.assertEqual(code(a), code(b))                                # same code; only the comments are translated

    def test_readme_code_runs(self):
        """Run every Python block of the README, in order, in a scratch folder that holds the example data."""
        import shutil
        import tempfile
        blocks = self.blocks('README.md')
        script = ("import matplotlib\nmatplotlib.use('Agg')\nimport matplotlib.pyplot as plt\n" +
                  '\n'.join(b + "\nplt.close('all')\n" for b in blocks) + "\nprint('README OK')\n")
        tmp = tempfile.mkdtemp(prefix='expost_readme_')
        try:
            shutil.copytree(os.path.join(ROOT, 'examples', 'data'), os.path.join(tmp, 'examples', 'data'))
            path = os.path.join(tmp, 'readme_blocks.py')
            with io.open(path, 'w', encoding='utf-8') as f:
                f.write(script)
            env = helpers.child_env()
            res = subprocess.run([sys.executable, '-W', 'error::UserWarning', path], cwd=tmp, env=env, stdout=subprocess.PIPE,
                                 stderr=subprocess.PIPE, timeout=600)
            out = res.stdout.decode('utf-8', 'replace')
            self.assertEqual(res.returncode, 0, res.stderr.decode('utf-8', 'replace')[-3000:])
            self.assertTrue(out.rstrip().endswith('README OK'))
            written = sorted(os.listdir(os.path.join(tmp, 'out'))) if os.path.isdir(os.path.join(tmp, 'out')) else []
            self.assertGreaterEqual(len(written), 3, written)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    unittest.main()
