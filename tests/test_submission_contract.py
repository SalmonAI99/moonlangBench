"""Offline regression tests against the pinned upstream submission protocol."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_site import _parse_github_raw_base, ingest_registry_entry
from validate_submissions import check_entry
from programbench.package import _upload_artifacts
from programbench.submission import (
    benchmark_instances, recombine_eval_json, split_eval_json, test_results_map,
)


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def entry(self):
        entry = self.root / "run"
        (entry / "_stats").mkdir(parents=True)
        self.iid = next(iter(benchmark_instances()))
        (entry / "pointer.yaml").write_text(yaml.safe_dump({
            "submission_id": "run", "source": "https://github.com/user/run", "commit": "a" * 40,
        }))
        (entry / "submission.yaml").write_text(yaml.safe_dump({"system": {
            "model": "Model", "provider": "Provider", "agent": "Agent",
            "is_os_model": False, "is_os_scaffold": True,
        }}))
        (entry / "_stats/score.json").write_text(json.dumps({self.iid: {"main/test": True}}))
        return entry

    def test_split_roundtrip_and_idempotence(self):
        iid = "task"
        data = {"log": [{"output": "heavy"}], "custom": {"preserve": True}, "test_results": [
            {"name": "same", "branch": b, "status": "failure", "extra": {"message": b, "text": [1, 2]}}
            for b in ("a", "b")
        ]}
        path = self.root / f"{iid}.eval.json"
        path.write_text(json.dumps(data))
        split_eval_json(self.root, iid)
        log = self.root / f"{iid}.eval.log.json"
        first = log.read_bytes()
        self.assertEqual(set(json.loads(first)["failures"]), {"a/same", "b/same"})
        split_eval_json(self.root, iid)
        self.assertEqual(log.read_bytes(), first)
        self.assertTrue(recombine_eval_json(self.root, iid))
        self.assertEqual(json.loads(path.read_text()), data)

    def test_expected_tests_and_branch_keys(self):
        path = self.root / "eval.json"
        path.write_text(json.dumps({"test_branches": ["a"], "test_results": [
            {"name": name, "branch": "a", "status": "passed", "extra": {}}
            for name in ("expected", "agent-added")
        ]}))
        self.assertEqual(test_results_map(path, {"branches": {"a": {"tests": ["expected"]}}}),
                         {"a/expected": True})

    def test_upload_paths_and_sidecars(self):
        task = self.root / "task"
        task.mkdir()
        artifact = task / "submission.tar.gz"
        artifact.write_bytes(b"artifact")
        api = Mock()
        _upload_artifacts(api, "org/exact-dataset", [(task, "task", artifact.name)], set(), False)
        self.assertFalse(artifact.exists())
        self.assertEqual((task / "submission.tar.gz.url").read_text().strip(),
                         "https://huggingface.co/datasets/org/exact-dataset/resolve/main/task/submission.tar.gz")
        self.assertEqual(len((task / "submission.tar.gz.sha256").read_text().strip()), 64)
        self.assertEqual(api.upload_large_folder.call_args.kwargs["repo_id"], "org/exact-dataset")

    def test_failed_upload_keeps_artifact(self):
        path = self.root / "submission.tar.gz"
        path.write_bytes(b"artifact")
        api = Mock()
        api.upload_large_folder.side_effect = RuntimeError("offline")
        with self.assertRaises(RuntimeError):
            _upload_artifacts(api, "org/run", [(self.root, "task", path.name)], set(), False)
        self.assertTrue(path.exists())
        self.assertFalse((self.root / "submission.tar.gz.url").exists())

    def test_registry_valid_and_full_benchmark_denominator(self):
        entry = self.entry()
        self.assertEqual(check_entry(entry), [])
        run = ingest_registry_entry(entry, {}, self.root / "output")
        self.assertAlmostEqual(run["score"], 1 / len(benchmark_instances()))
        self.assertEqual(run["remote_base_url"], "https://raw.githubusercontent.com/user/run/" + "a" * 40 + "/")

    def test_registry_rejects_numeric_scores_and_heavy_files(self):
        entry = self.entry()
        (entry / "_stats/score.json").write_text(json.dumps({self.iid: 1.0}))
        (entry / "submission.tar.gz").write_bytes(b"heavy")
        errors = check_entry(entry)
        self.assertTrue(any("boolean" in e for e in errors))
        self.assertTrue(any("only pointer" in e for e in errors))

    def test_pointer_requires_immutable_commit(self):
        with self.assertRaises(ValueError):
            _parse_github_raw_base({"source": "https://github.com/user/run", "commit": "main"})

    def test_registration_custom_registry_fork_destination(self):
        import submit
        from types import SimpleNamespace
        entry = self.entry()
        (entry / '.git').mkdir()
        plan = SimpleNamespace(commit='a' * 40, branch='add-run', submission_id='run',
                               title='Add run', body='Submission')
        def git(cwd, *args):
            if args == ('status', '--porcelain'):
                return ''
            if args == ('rev-parse', 'HEAD'):
                return 'a' * 40
            return ''
        responses = [SimpleNamespace(stdout=x) for x in
                     ('false', '', 'contributor', 'https://github.com/registry/pull/1')]
        with patch('programbench.register.build_plan', return_value=plan), \
             patch('programbench.register._git', side_effect=git) as git_mock, \
             patch('programbench.register._commit'), \
             patch('programbench.register.write_entry'), \
             patch.object(submit.shutil, 'which', return_value='/bin/gh'), \
             patch.object(submit.subprocess, 'run', side_effect=responses):
            result = submit.register_submission(entry, submit.DEFAULT_REGISTRY_URL)
        self.assertTrue(result.pr_url)
        clone_calls = [c for c in git_mock.call_args_list if c.args[1] == 'clone']
        self.assertEqual(clone_calls[0].args[4],
                         'https://github.com/contributor/moonBench-submissions')

    def test_registration_rejects_submission_branch_as_default(self):
        import submit
        from types import SimpleNamespace
        entry = self.entry()
        (entry / '.git').mkdir()
        plan = SimpleNamespace(commit='a' * 40, branch='add-run')
        def git(cwd, *args):
            if args == ('rev-parse', 'HEAD'):
                return 'a' * 40
            if args == ('branch', '--show-current'):
                return 'add-run'
            return ''
        with patch('programbench.register.build_plan', return_value=plan), \
             patch('programbench.register._git', side_effect=git) as git_mock, \
             patch.object(submit.shutil, 'which', return_value=None):
            with self.assertRaisesRegex(ValueError, 'separate base branch'):
                submit.register_submission(entry, submit.DEFAULT_REGISTRY_URL)
        self.assertFalse(any(c.args[1] == 'push' for c in git_mock.call_args_list))

    def test_bad_yaml_is_reported(self):
        entry = self.entry()
        (entry / "submission.yaml").write_text("system: [broken")
        self.assertTrue(check_entry(entry))


if __name__ == "__main__":
    unittest.main()
