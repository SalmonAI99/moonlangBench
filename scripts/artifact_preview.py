#!/usr/bin/env python3
"""Optional static viewer previews. Never extract or execute archive contents."""
import argparse
import gzip
import json
from pathlib import Path
import re
import tarfile

MAX_FILE_BYTES = 80_000
MAX_PREVIEW_BYTES = 1_000_000
MAX_SCAN_BYTES = 32_000_000
MAX_MEMBERS = 2_000
SKIP_DIRS = {'.git', '.mooncakes', '_build', 'target', 'node_modules', '__pycache__',
             '.venv', 'venv', '.observations', 'observations', '.cache'}
LANGUAGES = {'.mbt': 'MoonBit', '.mbti': 'MoonBit', '.c': 'C', '.h': 'C',
             '.rs': 'Rust', '.py': 'Python', '.sh': 'Shell', '.js': 'JavaScript',
             '.ts': 'TypeScript', '.go': 'Go'}
TEXT_EXTENSIONS = set(LANGUAGES) | {'.md', '.txt', '.json', '.toml', '.yaml', '.yml'}
TEXT_NAMES = {'moon.mod', 'moon.pkg', 'Makefile', 'Dockerfile', 'LICENSE', 'NOTICE'}


class ScanLimit(Exception):
    pass


class BoundedReader:
    def __init__(self, source, limit):
        self.source, self.remaining = source, limit

    def read(self, size):
        if self.remaining <= 0:
            raise ScanLimit()
        data = self.source.read(min(size, self.remaining))
        self.remaining -= len(data)
        return data


def safe_name(name):
    if name.startswith('/') or '\\' in name or re.match(r'^[A-Za-z]:', name):
        return None
    parts = [p for p in name.split('/') if p != '.']
    if not parts or any(p in ('', '..') or any(ord(c) < 32 for c in p) for p in parts):
        return None
    if any(p in SKIP_DIRS or p.startswith('.') for p in parts):
        return None
    return '/'.join(parts)


def inspect_tarball(tar_path, max_preview_bytes=MAX_FILE_BYTES):
    """Return bounded UTF-8 text previews; binaries, links and oversized files are omitted.

    Counts describe previewed files only, not authoritative repository language stats.
    The decompressed stream is capped, including skipped data and extended headers.
    """
    tar_path = Path(tar_path)
    result = {'schema_version': 1, 'exists': tar_path.is_file(), 'size': 0,
              'files': [], 'lang_lines': {}, 'mbt_files': 0, 'mbt_lines': 0,
              'file_count': 0, 'omitted': 0, 'limited': False}
    if not result['exists']:
        return result
    result['size'] = tar_path.stat().st_size
    remaining = MAX_PREVIEW_BYTES
    seen = set()
    try:
        with gzip.open(tar_path, 'rb') as source:
            with tarfile.open(fileobj=BoundedReader(source, MAX_SCAN_BYTES), mode='r|') as archive:
                for index, member in enumerate(archive):
                    if index >= MAX_MEMBERS:
                        result['limited'] = True
                        break
                    name = safe_name(member.name)
                    base = name.rsplit('/', 1)[-1] if name else ''
                    ext = Path(base).suffix.lower()
                    if (not name or not member.isfile() or member.issparse() or name in seen
                            or member.size > max_preview_bytes
                            or (ext not in TEXT_EXTENSIONS and base not in TEXT_NAMES)):
                        result['omitted'] += 1
                        continue
                    seen.add(name)
                    if member.size > remaining:
                        result['limited'] = True
                        break
                    raw = archive.extractfile(member).read(member.size)
                    if any(b < 32 and b not in (9, 10, 13) for b in raw):
                        result['omitted'] += 1
                        continue
                    try:
                        text = raw.decode('utf-8')
                    except UnicodeDecodeError:
                        result['omitted'] += 1
                        continue
                    remaining -= len(raw)
                    lines = text.count('\n') + int(bool(text) and not text.endswith('\n'))
                    lang = 'MoonBit' if base.startswith('moon.') else LANGUAGES.get(ext, 'Text')
                    result['files'].append({'path': name, 'size': member.size,
                                            'lines': lines, 'lang': lang, 'preview': text})
                    result['lang_lines'][lang] = result['lang_lines'].get(lang, 0) + lines
    except ScanLimit:
        result['limited'] = True
    result['files'].sort(key=lambda f: (f['lang'] != 'MoonBit', f['path']))
    result['file_count'] = len(result['files'])
    result['mbt_files'] = sum(f['path'].endswith('.mbt') for f in result['files'])
    result['mbt_lines'] = result['lang_lines'].get('MoonBit', 0)
    return result


def generate_previews(run_dir):
    """Only local archives are read; existing previews survive an uploaded rerun."""
    written = 0
    for task in sorted(Path(run_dir).iterdir()):
        if not task.is_dir() or task.is_symlink() or task.name.startswith(('.', '_')):
            continue
        archive = task / 'submission.tar.gz'
        if not archive.is_file() or archive.is_symlink():
            continue
        preview = inspect_tarball(archive)
        target = task / 'artifacts.json'
        # Atomic replacement also avoids following an existing output symlink.
        import tempfile
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=task, delete=False) as out:
            json.dump(preview, out, ensure_ascii=False)
            out.write('\n')
            tmp = Path(out.name)
        tmp.replace(target)
        written += 1
    return written


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path, help='Run containing local <task>/submission.tar.gz archives')
    args = parser.parse_args()
    print(f'Wrote {generate_previews(args.run_dir)} artifacts.json preview(s).')


if __name__ == '__main__':
    main()
