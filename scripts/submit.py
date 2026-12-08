#!/usr/bin/env python3
"""ProgramBench's pinned submission CLI, with the MoonBit registry default.

Install requirements.txt first. Package, publish, verify (including Docker Tier-1)
and recombine are upstream commands, not approximations of their file formats.
"""
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

DEFAULT_REGISTRY_URL = "https://github.com/SalmonAI99/moonBench-submissions"


def register_submission(submission_dir, registry, source=None, commit=None):
    """Upstream entry format; explicit clone destination supports custom registry names.

    The pinned upstream fork path assumes the registry is named 'submissions'.
    Our registry is 'moonBench-submissions', so clone the fork explicitly instead.
    """
    from programbench.register import (
        RegisterResult, _commit, _git, _slug, _to_https, build_plan, write_entry,
    )
    plan = build_plan(submission_dir, registry, source, commit)
    if not re.fullmatch(r"[0-9a-fA-F]{40}", plan.commit):
        raise ValueError("Registration requires a full immutable commit SHA")
    if not (submission_dir / ".git").exists():
        raise ValueError("Publish the run in its own git repository before registering")
    if _git(submission_dir, "status", "--porcelain"):
        raise ValueError("Submission has uncommitted changes; publish them before registering")
    if _git(submission_dir, "rev-parse", "HEAD") != plan.commit:
        raise ValueError("Register from a checkout of the exact scored commit")
    slug = _slug(registry)
    clone = Path(tempfile.mkdtemp(prefix="moonbench-register-")) / "registry"
    head = plan.branch
    clone_url = _to_https(registry)
    has_gh = bool(shutil.which("gh"))

    def gh(*args):
        return subprocess.run(["gh", *args], check=True, capture_output=True, text=True).stdout.strip()

    if has_gh and gh("api", f"repos/{slug}", "--jq", ".permissions.push") != "true":
        gh("repo", "fork", slug, "--clone=false")
        login = gh("api", "user", "--jq", ".login")
        clone_url = f"https://github.com/{login}/{slug.split('/')[-1]}"
        head = f"{login}:{plan.branch}"
    _git(clone.parent, "clone", "--depth", "1", clone_url, str(clone))
    base_branch = _git(clone, "branch", "--show-current")
    if base_branch == plan.branch:
        raise ValueError(
            f"Registry default branch is {plan.branch!r}, the submission branch itself. "
            "A PR needs a separate base branch. Ask the registry owner to create/set "
            "a main branch before registering again. "
            f"Existing clone retained at {clone}; no remote changes made."
        )
    _git(clone, "checkout", "-b", plan.branch)
    write_entry(plan, submission_dir, clone)
    _git(clone, "add", f"submissions/{plan.submission_id}")
    _commit(clone, plan.title)
    if not has_gh:
        return RegisterResult(plan, None, f"Entry committed in {clone}. Push {plan.branch} to your fork and open a PR to {registry}.")
    _git(clone, "push", "-u", "origin", plan.branch)
    url = gh("pr", "create", "--repo", slug, "--head", head, "--title", plan.title, "--body", plan.body)
    shutil.rmtree(clone.parent)
    return RegisterResult(plan, url, None)


def package_with_previews(run_dir, upload_to=None, overwrite=False):
    from artifact_preview import generate_previews
    # Upstream may delete local tarballs after upload, so preview them first.
    generate_previews(run_dir)
    return _upstream_package_run(run_dir, upload_to=upload_to, overwrite=overwrite)


_upstream_package_run = None


def main():
    try:
        from programbench.cli.submit import app
        import programbench.register as registration
    except ImportError as exc:
        raise SystemExit("Install the pinned toolchain: python3 -m pip install -r requirements.txt") from exc
    import programbench.package as packaging
    global _upstream_package_run
    _upstream_package_run = packaging.package_run
    packaging.package_run = package_with_previews
    registration.REGISTRY_DEFAULT = DEFAULT_REGISTRY_URL
    registration.register_submission = register_submission
    try:
        app()
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or exc.stdout or "No diagnostic output").strip()
        raise SystemExit(f"Command failed (exit {exc.returncode}): {exc.cmd}\n{detail}") from None
    except ValueError as exc:
        raise SystemExit(str(exc)) from None


if __name__ == "__main__":
    main()
