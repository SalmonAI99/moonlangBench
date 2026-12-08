import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import artifact_preview as preview
import submit


class PreviewTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.task = self.root / 'task'
        self.task.mkdir()
        self.archive = self.task / 'submission.tar.gz'

    def make_archive(self, files):
        with tarfile.open(self.archive, 'w:gz') as archive:
            for name, content in files:
                member = tarfile.TarInfo(name)
                member.size = len(content)
                archive.addfile(member, io.BytesIO(content))
            link = tarfile.TarInfo('link.mbt')
            link.type = tarfile.SYMTYPE
            link.linkname = '/etc/passwd'
            archive.addfile(link)

    def test_safe_text_preview(self):
        self.make_archive([
            ('./src/main.mbt', b'fn main { println("<script>") }\n'),
            ('moon.mod.json', b'{"name":"demo"}'),
            ('../escape.mbt', b'bad'), ('/absolute.mbt', b'bad'),
            ('C:/drive.mbt', b'bad'), ('a\\b.mbt', b'bad'),
            ('_build/cache.mbt', b'bad'), ('.env', b'SECRET'),
            ('binary.mbt', b'\x00\x01'), ('huge.mbt', b'x' * 80001),
            ('invalid.txt', b'\xff'),
        ])
        before = self.archive.read_bytes()
        self.assertEqual(preview.generate_previews(self.root), 1)
        data = json.loads((self.task / 'artifacts.json').read_text())
        self.assertEqual({f['path'] for f in data['files']}, {'src/main.mbt', 'moon.mod.json'})
        self.assertEqual(self.archive.read_bytes(), before)
        self.assertFalse((self.root / 'escape.mbt').exists())
        self.assertEqual(data['mbt_files'], 1)

    def test_limits(self):
        self.make_archive([('a.mbt', b'x' * 100), ('b.mbt', b'y' * 100)])
        with patch.object(preview, 'MAX_PREVIEW_BYTES', 150):
            data = preview.inspect_tarball(self.archive)
            self.assertTrue(data['limited'])
            self.assertEqual(len(data['files']), 1)
        with patch.object(preview, 'MAX_SCAN_BYTES', 512):
            self.assertTrue(preview.inspect_tarball(self.archive)['limited'])
        with patch.object(preview, 'MAX_MEMBERS', 1):
            self.assertTrue(preview.inspect_tarball(self.archive)['limited'])

    def test_preview_before_upload_and_rerun(self):
        self.make_archive([('main.mbt', b'fn main {}')])
        def upstream(run_dir, **kwargs):
            self.assertTrue((self.task / 'artifacts.json').exists())
            self.archive.unlink()  # simulate successful upstream upload
            return 'packaged'
        with patch.object(submit, '_upstream_package_run', upstream):
            self.assertEqual(submit.package_with_previews(self.root, 'org'), 'packaged')
        original = (self.task / 'artifacts.json').read_bytes()
        self.assertEqual(preview.generate_previews(self.root), 0)
        self.assertEqual((self.task / 'artifacts.json').read_bytes(), original)

    def test_package_cli_generates_preview(self):
        import subprocess
        from programbench.submission import benchmark_instances
        self.make_archive([('main.mbt', b'fn main {}')])
        iid = next(iter(benchmark_instances()))
        task = self.root / iid
        self.task.rename(task)
        (task / f'{iid}.eval.json').write_text(json.dumps({'test_results': [], 'test_branches': []}))
        cli = Path(__file__).resolve().parents[1] / 'scripts/submit.py'
        subprocess.run([sys.executable, str(cli), 'package', str(self.root)],
                       check=True, capture_output=True, text=True)
        self.assertTrue((task / 'artifacts.json').exists())
        self.assertTrue((self.root / 'submission.yaml').exists())
        self.assertTrue((self.root / '_stats/score.json').exists())
        self.assertTrue((task / 'submission.tar.gz').exists())

    def test_invalid_archive_does_not_overwrite_preview(self):
        self.archive.write_bytes(b'not gzip')
        target = self.task / 'artifacts.json'
        target.write_text('existing')
        with self.assertRaises(OSError):
            preview.generate_previews(self.root)
        self.assertEqual(target.read_text(), 'existing')


if __name__ == '__main__':
    unittest.main()
