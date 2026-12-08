#!/usr/bin/env python3
"""
ProgramBench MoonBit Static Site Generator.

Builds a faithful ProgramBench-style static dashboard with:
  - Leaderboard + Pareto scatter chart (Cost / Turns / Tokens)
  - Per-run detail page (Histogram, Cumulative curve, Original -> MoonBit language matrix,
    system/instance prompt card, and per-instance table)
  - Model x Task interactive canvas heatmap + Head-to-Head comparison scatter
  - Per-task detail page
  - Full 3-column interactive Trace Viewer (/trace/<run>/<task>/) with:
      * Sidebar stats, score bar, token breakdown, and attached artifact links
      * Turn-by-turn timeline (Focus/Full toggle, jump to turn, thinking + commands + outputs)
      * Right-rail per-turn SVG sparklines (cumulative cost, context size, output tokens,
        observation size, command time)
      * Tests tab (module-grouped pass/fail breakdown from *.eval.json)
      * Task prompt tab (system + instance prompts)
      * Artifacts tab (browse & view rebuilt MoonBit source files + download submission.tar.gz)

Usage:
  python3 build_programbench_site.py \
    --run /Users/mac-mini-03/Projects/benchmarks/mini-swe-agent/programbench-moonbit-20261207-232158 \
    --out /Users/mac-mini-03/Projects/rea-work/programbench-viewer/dist
"""

from __future__ import annotations

import argparse
import html
import json
import os
import re
import shutil
import sys
import tarfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from yaml import safe_load as load_yaml
from programbench.submission import benchmark_instances, test_results_map

# Known metadata for ProgramBench tasks (fallback parses owner__repo.sha)
KNOWN_TASKS: dict[str, dict[str, str]] = {
    "abishekvashok__cmatrix.5c082c6": {
        "repo": "abishekvashok/cmatrix",
        "language": "C",
        "description": 'Terminal based "The Matrix" like implementation',
    },
    "agourlay__zip-password-finder.704700d": {
        "repo": "agourlay/zip-password-finder",
        "language": "Rust",
        "description": "Find the password of protected ZIP files.",
    },
    "ajeetdsouza__zoxide.67ca1bc": {
        "repo": "ajeetdsouza/zoxide",
        "language": "Rust",
        "description": "A smarter cd command. Supports all major shells.",
    },
    "alecthomas__chroma.8d04def": {
        "repo": "alecthomas/chroma",
        "language": "Go",
        "description": "A general purpose syntax highlighter in pure Go",
    },
    "alexpovel__srgn.89f943b": {
        "repo": "alexpovel/srgn",
        "language": "Rust",
        "description": "A grep-like tool which understands source code syntax and allows for manipulation in addition to search",
    },
}

EXT_TO_LANG = {
    ".mbt": "MoonBit",
    ".mbti": "MoonBit",
    ".c": "C",
    ".h": "C",
    ".cc": "C++",
    ".cpp": "C++",
    ".rs": "Rust",
    ".go": "Go",
    ".py": "Python",
    ".sh": "Shell",
    ".js": "JavaScript",
    ".ts": "TypeScript",
}

TEXT_EXTENSIONS = {
    ".mbt", ".mbti", ".pkg", ".mod", ".c", ".h", ".cc", ".cpp", ".rs", ".go",
    ".py", ".sh", ".json", ".toml", ".yaml", ".yml", ".md", ".txt", ".gitignore",
}


def load_reference_tasks(trace_index_path: Path | None) -> dict[str, dict[str, str]]:
    tasks = dict(KNOWN_TASKS)
    if trace_index_path and trace_index_path.exists():
        data = json.loads(trace_index_path.read_text(encoding="utf-8"))
        lang_norm = {"c": "C", "cpp": "C++", "c++": "C++", "go": "Go", "rs": "Rust", "rust": "Rust", "py": "Python", "python": "Python", "sh": "Shell"}
        for t in data.get("tasks", []):
            tid = t["id"]
            if tid not in tasks:
                tasks[tid] = {
                    "repo": t.get("repo", tid),
                    "language": lang_norm.get(str(t.get("language", "")).lower(), t.get("language", "Unknown")),
                    "description": "",
                }
    return tasks


def infer_task_meta(tid: str, catalog: dict[str, dict[str, str]]) -> dict[str, str]:
    if tid in catalog:
        return {"id": tid, **catalog[tid]}
    base = tid.rsplit(".", 1)[0]
    repo = base.replace("__", "/", 1) if "__" in base else base
    return {"id": tid, "repo": repo, "language": "Unknown", "description": ""}


def infer_provider_and_logo(model_name: str) -> tuple[str, str, str]:
    low = model_name.lower()
    if "claude" in low or "anthropic" in low:
        return ("Anthropic", "anthropic.svg", "#d97757")
    if "gpt" in low or "openai" in low or low.startswith("o1") or low.startswith("o3"):
        return ("OpenAI", "openai.svg", "#10a37f")
    if "gemini" in low or "google" in low:
        return ("Google", "google.svg", "#ea4335")
    if "muse" in low or "llama" in low or "meta" in low:
        return ("Meta", "meta.svg", "#3b82f6")
    if "glm" in low or "zhipu" in low:
        return ("Z.ai", "zai.svg", "#8b5cf6")
    return ("MoonBit", "moonbit.svg", "#ec4899")


def pretty_model_name(raw_model: str, effort: str | None) -> str:
    name = raw_model.split("/", 1)[-1]
    name = name.replace("gpt-", "GPT ").replace("claude-", "Claude ").replace("-", " ")
    # Title-case words while preserving version numbers / acronyms
    parts = []
    for w in name.split():
        if w.upper() in {"GPT", "GLM", "API"}:
            parts.append(w.upper())
        elif w[0].isdigit():
            parts.append(w)
        else:
            parts.append(w.capitalize())
    label = " ".join(parts)
    if effort:
        label += f" ({effort})"
    return label + " [MoonBit]"


def extract_traj_metrics(traj: dict[str, Any]) -> dict[str, Any]:
    info = traj.get("info", {})
    cfg = info.get("config", {})
    stats = info.get("model_stats", {})
    messages = traj.get("messages", [])

    model_cfg = cfg.get("model", {})
    raw_model = model_cfg.get("model_name") or "unknown"
    effort = (model_cfg.get("model_kwargs") or {}).get("reasoning", {}).get("effort")
    mini_ver = info.get("mini_version") or ""
    exit_status = info.get("exit_status") or ""

    system_prompt = ""
    instance_prompt = ""
    total_input = 0
    total_output = 0
    total_cached = 0
    total_reasoning = 0
    turns = 0
    stamps: list[float] = []

    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        if role == "system" and isinstance(msg.get("content"), str):
            system_prompt = msg["content"]
            continue
        if role == "user" and not instance_prompt and isinstance(msg.get("content"), str):
            instance_prompt = msg["content"]
            continue
        extra = msg.get("extra") or {}
        ts = extra.get("timestamp")
        if isinstance(ts, (int, float)):
            stamps.append(float(ts))

        if msg.get("object") == "response" or role == "assistant":
            turns += 1
            u = msg.get("usage") or (extra.get("response") or {}).get("usage") or {}
            if "input_tokens" in u or "output_tokens" in u:
                total_input += int(u.get("input_tokens") or 0)
                total_output += int(u.get("output_tokens") or 0)
                total_cached += int((u.get("input_tokens_details") or {}).get("cached_tokens") or 0)
                total_reasoning += int((u.get("output_tokens_details") or {}).get("reasoning_tokens") or 0)
            elif "prompt_tokens" in u or "completion_tokens" in u:
                total_input += int(u.get("prompt_tokens") or 0)
                total_output += int(u.get("completion_tokens") or 0)
                total_cached += int((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
                total_reasoning += int((u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)

    duration = (max(stamps) - min(stamps)) if len(stamps) >= 2 else None
    created_ts = min(stamps) if stamps else None
    return {
        "raw_model": raw_model,
        "effort": effort,
        "mini_version": mini_ver,
        "exit_status": exit_status,
        "api_calls": int(stats.get("api_calls") or turns),
        "turns": turns,
        "cost": float(stats.get("instance_cost") or 0.0),
        "input_tokens": total_input,
        "output_tokens": total_output,
        "cached_tokens": total_cached,
        "reasoning_tokens": total_reasoning,
        "duration": duration,
        "created_ts": created_ts,
        "system_prompt": system_prompt,
        "instance_prompt": instance_prompt,
    }


def inspect_tarball(tar_path: Path, max_preview_bytes: int = 80_000) -> dict[str, Any]:
    """Inspect submission.tar.gz: list source files, count MoonBit/C/etc lines, and cache previews."""
    if not tar_path.exists():
        return {"exists": False, "size": 0, "files": [], "lang_lines": {}, "solution_language": "MoonBit"}

    lang_lines: dict[str, int] = {}
    files_manifest: list[dict[str, Any]] = []
    skipped_dirs = {".git", ".observations", "observations", "_build", "target", ".mooncakes"}
    skipped_files = {".gitignore", ".gitattributes", ".gitmodules", ".gitkeep"}

    with tarfile.open(tar_path, "r:gz") as tf:
        members = [m for m in tf.getmembers() if m.isfile()]
        for m in sorted(members, key=lambda x: x.name):
            rel = re.sub(r"^(?:\./)+", "", m.name).lstrip("/")
            if not rel:
                continue
            parts = rel.split("/")
            base = parts[-1]
            is_aux = any(p in skipped_dirs for p in parts[:-1]) or base in skipped_files or base.startswith(".git")
            ext = os.path.splitext(base)[1].lower()
            is_moon_meta = base in {"moon.pkg", "moon.mod", "moon.mod.json", "moon.pkg.json", "compile.sh", "Makefile"}

            preview: str | None = None
            lines_count = 0
            if not is_aux and (ext in TEXT_EXTENSIONS or is_moon_meta):
                try:
                    raw = tf.extractfile(m).read(max_preview_bytes + 1)
                    if b"\x00" not in raw[:2048]:
                        truncated = len(raw) > max_preview_bytes
                        text = raw[:max_preview_bytes].decode("utf-8", errors="replace")
                        lines_count = text.count("\n") + (1 if text and not text.endswith("\n") else 0)
                        if ext in EXT_TO_LANG:
                            lang = EXT_TO_LANG[ext]
                            lang_lines[lang] = lang_lines.get(lang, 0) + lines_count
                        preview = text + ("\n\n/* ... truncated at 80 KB; download submission.tar.gz for full file ... */" if truncated else "")
                except Exception:
                    pass

            if not is_aux:
                files_manifest.append({
                    "path": rel,
                    "size": m.size,
                    "lines": lines_count,
                    "lang": "MoonBit" if is_moon_meta and base.startswith("moon.") else EXT_TO_LANG.get(ext, "Shell" if base == "compile.sh" else "Other"),
                    "preview": preview,
                })

    # Prioritize MoonBit files first in display order
    def sort_key(f: dict[str, Any]) -> tuple[int, str]:
        p = f["path"]
        if p in {"compile.sh", "moon.mod", "moon.mod.json", "moon.pkg", "moon.pkg.json"}:
            return (0, p)
        if p.endswith(".mbt") or p.endswith(".mbti"):
            return (1, p)
        if p.endswith(".c") or p.endswith(".h"):
            return (2, p)
        return (3, p)

    files_manifest.sort(key=sort_key)

    return {
        "exists": True,
        "size": tar_path.stat().st_size,
        "file_count": len(files_manifest),
        "mbt_files": sum(1 for f in files_manifest if f["path"].endswith(".mbt")),
        "mbt_lines": lang_lines.get("MoonBit", 0),
        "lang_lines": lang_lines,
        "solution_language": "MoonBit",
        "files": files_manifest,
    }


def compute_histogram(scores: list[float]) -> dict[str, Any]:
    labels = [f"{i}-{i+5}%" for i in range(0, 100, 5)]
    counts = [0] * 20
    for s in scores:
        pct = max(0.0, min(100.0, s * 100.0))
        bucket = min(19, int(pct // 5))
        counts[bucket] += 1
    n = len(scores) or 1
    return {"labels": labels, "data": [round(c / n * 100.0, 2) for c in counts]}


def compute_cumulative(scores: list[float]) -> dict[str, Any]:
    thresholds = list(range(0, 101))
    n = len(scores) or 1
    data = [round(sum(1 for s in scores if s * 100.0 >= t) / n * 100.0, 2) for t in thresholds]
    return {"thresholds": thresholds, "data": data}


def ingest_run(run_dir: Path, slug: str | None, label: str | None, catalog: dict[str, dict[str, str]],
               out_artifacts_dir: Path, link_mode: str = "copy",
               submission_meta: dict[str, Any] | None = None) -> dict[str, Any]:
    meta_sub = submission_meta or {}
    meta_sys = meta_sub.get("system") or {}
    run_slug = slug or meta_sub.get("submission_id") or re.sub(r"[^a-z0-9-]+", "-", run_dir.name.lower()).strip("-")
    instances: list[dict[str, Any]] = []
    first_meta: dict[str, Any] | None = None
    known = benchmark_instances()

    for child in sorted(run_dir.iterdir()):
        if not child.is_dir() or child.name.startswith("_") or child.name.startswith("."):
            continue
        tid = child.name
        eval_file = child / f"{tid}.eval.json"
        traj_file = child / f"{tid}.traj.json"
        tar_file = child / "submission.tar.gz"
        tar_url_file = child / "submission.tar.gz.url"
        precomputed_art = child / "artifacts.json"
        if not eval_file.exists() and not traj_file.exists():
            continue

        task_meta = infer_task_meta(tid, catalog)
        ev = json.loads(eval_file.read_text(encoding="utf-8")) if eval_file.exists() else {}
        if tid not in known:
            raise ValueError(f"Unknown ProgramBench instance: {tid}")
        tests = test_results_map(eval_file, known[tid]) if eval_file.exists() else {}
        passed = sum(tests.values())
        total = len(tests)
        score = (passed / total) if total > 0 else 0.0

        traj = json.loads(traj_file.read_text(encoding="utf-8")) if traj_file.exists() else {}
        tm = extract_traj_metrics(traj) if traj else {
            "raw_model": "unknown", "effort": None, "mini_version": "", "exit_status": "",
            "api_calls": 0, "turns": 0, "cost": 0.0, "input_tokens": 0, "output_tokens": 0,
            "cached_tokens": 0, "reasoning_tokens": 0, "duration": None, "created_ts": None,
            "system_prompt": "", "instance_prompt": "",
        }
        if first_meta is None and tm["raw_model"] != "unknown":
            first_meta = tm

        # Inspect submission.tar.gz (or reuse precomputed artifacts.json) and publish under data/runs/<slug>/<tid>/
        if tar_file.exists():
            tar_info = inspect_tarball(tar_file)
        elif precomputed_art.exists():
            tar_info = json.loads(precomputed_art.read_text(encoding="utf-8"))
        else:
            tar_info = {"exists": False, "size": 0, "total_files": 0, "mbt_files": 0, "mbt_lines": 0, "languages": {}, "files": []}

        dest_dir = out_artifacts_dir / run_slug / tid
        dest_dir.mkdir(parents=True, exist_ok=True)

        # Preserve the packaged upstream eval schema verbatim.
        (dest_dir / f"{tid}.eval.json").write_text(json.dumps(ev), encoding="utf-8")

        # Copy trajectory JSON
        if traj_file.exists():
            shutil.copy2(traj_file, dest_dir / f"{tid}.traj.json")

        # Attach submission.tar.gz or external .url pointer
        if tar_file.exists() and link_mode != "none":
            dst_tar = dest_dir / "submission.tar.gz"
            if dst_tar.exists() or dst_tar.is_symlink():
                dst_tar.unlink()
            if link_mode == "symlink":
                dst_tar.symlink_to(tar_file.resolve())
            else:
                shutil.copy2(tar_file, dst_tar)
        elif tar_url_file.exists():
            shutil.copy2(tar_url_file, dest_dir / "submission.tar.gz.url")
            tar_info["download_url"] = tar_url_file.read_text(encoding="utf-8").strip()

        # Write artifacts manifest JSON for the interactive Artifacts tab
        (dest_dir / "artifacts.json").write_text(json.dumps(tar_info), encoding="utf-8")

        instances.append({
            "task_id": tid,
            "repo": task_meta["repo"],
            "language": task_meta["language"],
            "solution_language": "MoonBit",
            "description": task_meta["description"],
            "score": score,
            "passed": passed,
            "total": total,
            "error_code": ev.get("error_code"),
            "cost": tm["cost"],
            "calls": tm["api_calls"],
            "turns": tm["turns"],
            "input_tokens": tm["input_tokens"],
            "output_tokens": tm["output_tokens"],
            "cached_tokens": tm["cached_tokens"],
            "reasoning_tokens": tm["reasoning_tokens"],
            "duration": tm["duration"],
            "exit_status": tm["exit_status"],
            "tar_size": tar_info["size"],
            "mbt_files": tar_info.get("mbt_files", 0),
            "mbt_lines": tar_info.get("mbt_lines", 0),
            "has_tar": tar_info["exists"],
        })

    first_meta = first_meta or {}
    raw_model = first_meta.get("raw_model", run_dir.name)
    effort = first_meta.get("effort")
    model_display = label or meta_sys.get("model") or pretty_model_name(raw_model, effort)
    inferred_provider, inferred_logo, inferred_color = infer_provider_and_logo(meta_sys.get("provider") or raw_model)
    provider = meta_sys.get("provider") or inferred_provider
    logo = meta_sys.get("logo") or inferred_logo
    color = inferred_color
    agent_display = meta_sys.get("agent") or f"mini-SWE-agent {first_meta.get('mini_version', '')}".strip()

    n = len(instances) or 1
    n_total = len(known)
    scores = [x["score"] for x in instances] + [0.0] * (n_total - len(instances))
    mean_score = sum(scores) / n_total
    resolved = sum(1 for s in scores if s >= 1.0) / n_total
    almost_resolved = sum(1 for s in scores if s >= 0.95) / n_total
    total_cost = sum(x["cost"] for x in instances)
    total_calls = sum(x["calls"] for x in instances)
    total_out_tokens = sum(x["output_tokens"] for x in instances)
    total_mbt_lines = sum(x["mbt_lines"] for x in instances)

    release_date_str = meta_sys.get("release_date")
    if release_date_str:
        try:
            dt = datetime.fromisoformat(str(release_date_str)).replace(tzinfo=timezone.utc)
        except ValueError:
            dt = datetime.fromtimestamp(run_dir.stat().st_mtime, tz=timezone.utc)
    else:
        ts_list = [x["created_ts"] for x in [first_meta] if x.get("created_ts")]
        ts_sec = ts_list[0] if ts_list else run_dir.stat().st_mtime
        dt = datetime.fromtimestamp(ts_sec, tz=timezone.utc)

    return {
        "slug": run_slug,
        "dir_name": run_dir.name,
        "source_dir": str(run_dir),
        "model": model_display,
        "raw_model": raw_model,
        "provider": provider,
        "logo": logo,
        "color": color,
        "agent": agent_display,
        "language_constraint": meta_sys.get("language_constraint") or "MoonBit",
        "date_ms": int(dt.timestamp() * 1000),
        "date_str": dt.strftime("%b %d, %Y"),
        "score": mean_score,
        "resolved": resolved,
        "almost_resolved": almost_resolved,
        "cost": total_cost / n,
        "total_cost": total_cost,
        "calls": round(total_calls / n),
        "total_calls": total_calls,
        "tokens": round(total_out_tokens / n),
        "total_tokens": total_out_tokens,
        "total_mbt_lines": total_mbt_lines,
        "n_instances": len(instances),
        "system_prompt": first_meta.get("system_prompt", ""),
        "instance_prompt": first_meta.get("instance_prompt", ""),
        "histogram": compute_histogram(scores),
        "cumulative": compute_cumulative(scores),
        "instances": sorted(instances, key=lambda x: -x["score"]),
    }


def esc(v: Any) -> str:
    return html.escape("" if v is None else str(v), quote=True)


def fmt_bytes(n: int) -> str:
    if n >= 1024 * 1024:
        return f"{n / (1024 * 1024):.1f} MB"
    if n >= 1024:
        return f"{n / 1024:.1f} KB"
    return f"{n} B"


BASE_SCRIPTS = """<script>
function toggleTheme() {
  var html = document.documentElement;
  var current = html.getAttribute('data-theme');
  var next = current === 'dark' ? 'light' : 'dark';
  html.setAttribute('data-theme', next);
  localStorage.setItem('theme', next);
  location.reload();
}
function toggleInfoPopover(el) {
  var pop = el.querySelector('.info-popover');
  var wasActive = pop.classList.contains('active');
  document.querySelectorAll('.info-popover.active').forEach(function(p) { p.classList.remove('active'); });
  if (!wasActive) pop.classList.add('active');
}
document.addEventListener('click', function(e) {
  if (!e.target.closest('.th-info')) {
    document.querySelectorAll('.info-popover.active').forEach(function(p) { p.classList.remove('active'); });
  }
});
(function() {
  document.querySelectorAll('th[data-sort]').forEach(function(th) {
    th.style.cursor = 'pointer';
    th.addEventListener('click', function(e) {
      if (e.target.closest('.th-info')) return;
      var table = th.closest('table');
      var tbody = table.querySelector('tbody');
      var rows = Array.from(tbody.querySelectorAll('tr'));
      var idx = Array.from(th.parentNode.children).indexOf(th);
      var type = th.dataset.sort;
      var asc = th.classList.contains('sort-asc');
      th.parentNode.querySelectorAll('th').forEach(function(h) { h.classList.remove('sort-asc', 'sort-desc'); });
      th.classList.add(asc ? 'sort-desc' : 'sort-asc');
      rows.sort(function(a, b) {
        var av = a.children[idx].getAttribute('data-val');
        var bv = b.children[idx].getAttribute('data-val');
        if (type === 'num') {
          av = av === '' || av == null ? -Infinity : parseFloat(av);
          bv = bv === '' || bv == null ? -Infinity : parseFloat(bv);
        } else {
          av = (av || '').toLowerCase();
          bv = (bv || '').toLowerCase();
        }
        return (av < bv ? -1 : av > bv ? 1 : 0) * (asc ? 1 : -1);
      });
      rows.forEach(function(row, i) {
        tbody.appendChild(row);
        var rk = row.querySelector('.col-rank');
        if (rk) rk.textContent = i + 1;
      });
    });
  });
})();
</script>"""


def page_shell(title: str, active_nav: str, body_html: str, extra_head: str = "", extra_scripts: str = "", root: str = "") -> str:
    def nav_cls(k: str) -> str:
        return "nav-link active" if active_nav == k else "nav-link"

    return f"""<!DOCTYPE html>
<html lang="en" data-theme="light">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>{esc(title)}</title>
  <link rel="icon" type="image/png" href="{root}static/images/favicon.png">
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;600;700&display=swap" rel="stylesheet">
  <link href="https://fonts.googleapis.com/icon?family=Material+Icons+Outlined" rel="stylesheet">
  <link rel="stylesheet" href="{root}static/css/main.css">
  <link rel="stylesheet" href="{root}static/css/moonbit-extras.css">
  {extra_head}
  <link id="hljs-theme" rel="stylesheet" href="">
  <script>
    (function() {{
      var t = localStorage.getItem('theme') || (window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light');
      document.documentElement.setAttribute('data-theme', t);
      var base = 'https://cdnjs.cloudflare.com/ajax/libs/highlight.js/11.11.1/styles/';
      var link = document.getElementById('hljs-theme');
      function setHljsTheme() {{
        var cur = document.documentElement.getAttribute('data-theme');
        link.href = base + (cur === 'dark' ? 'github-dark.min.css' : 'github.min.css');
      }}
      setHljsTheme();
      new MutationObserver(setHljsTheme).observe(document.documentElement, {{attributes: true, attributeFilter: ['data-theme']}});
    }})();
  </script>
</head>
<body>
<div class="announcement-banner moonbit-banner">
  Target implementation language constraint: <strong>MoonBit only (<code>moon check --target native</code>)</strong> &middot; Local Evaluation Dashboard
</div>
<nav>
  <div class="nav-inner">
    <a href="{root}index.html" class="nav-brand"><span class="accent">./</span>ProgramBench <span class="brand-badge">MoonBit</span></a>
    <div class="nav-links">
      <a href="{root}index.html" class="{nav_cls('leaderboard')}">Leaderboard</a>
      <a href="{root}extended/index.html" class="{nav_cls('extended')}">Extended</a>
      <a href="{root}tasks/index.html" class="{nav_cls('tasks')}">Tasks</a>
      <a href="{root}submission-guide/index.html" class="{nav_cls('submit')}">Submit</a>
      <a href="https://github.com/SalmonAI99/moonlangBench" class="nav-link" target="_blank" rel="noopener">GitHub &#8599;</a>
      <button class="theme-toggle" onclick="toggleTheme()" aria-label="Toggle theme">
        <svg class="icon-sun" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="5"/><line x1="12" y1="1" x2="12" y2="3"/><line x1="12" y1="21" x2="12" y2="23"/><line x1="4.22" y1="4.22" x2="5.64" y2="5.64"/><line x1="18.36" y1="18.36" x2="19.78" y2="19.78"/><line x1="1" y1="12" x2="3" y2="12"/><line x1="21" y1="12" x2="23" y2="12"/><line x1="4.22" y1="19.78" x2="5.64" y2="18.36"/><line x1="18.36" y1="5.64" x2="19.78" y2="4.22"/></svg>
        <svg class="icon-moon" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/></svg>
      </button>
    </div>
  </div>
</nav>
<main>
{body_html}
</main>
<footer>
  <div class="footer-inner">
    <span>ProgramBench MoonBit Local Evaluation Viewer</span>
    <span class="footer-links">
      <a href="{root}index.html">Leaderboard</a>
      <a href="{root}extended/index.html">Extended Visualizations</a>
      <a href="{root}tasks/index.html">Tasks &amp; Heatmap</a>
    </span>
  </div>
</footer>
{BASE_SCRIPTS}
{extra_scripts}
<script src="https://cdnjs.cloudflare.com/ajax/libs/highlight.js/11.11.1/highlight.min.js"></script>
<script>if (window.hljs) hljs.highlightAll();</script>
</body>
</html>
"""


def build_index_page(runs: list[dict[str, Any]], all_tasks: list[dict[str, Any]], primary_run: dict[str, Any] | None) -> str:
    sorted_runs = sorted(runs, key=lambda r: -r["score"])
    rows_html = []
    side_items = []
    scatter_json = []

    for idx, r in enumerate(sorted_runs):
        rank = idx + 1
        rank_cls = f"rank-{rank}" if rank <= 3 else ""
        run_href = f"run/{r['slug']}/index.html"
        is_primary = bool(primary_run and r["slug"] == primary_run["slug"])
        row_cls = "clickable-row primary-run-row" if is_primary else "clickable-row"
        badge = '<span class="mb-pill">MoonBit</span>'
        rows_html.append(f"""
        <tr class="{row_cls}" data-href="{run_href}" data-provider="{esc(r['provider'])}">
          <td class="col-rank {rank_cls}">{rank}</td>
          <td class="col-model" data-val="{esc(r['model'])}">
            <img src="static/images/{esc(r['logo'])}" alt="{esc(r['provider'])}" class="org-logo">
            <div>
              <a class="model-link" href="{run_href}"><span class="model-name">{esc(r['model'])}</span></a>
              <span class="model-provider">{esc(r['provider'])} &middot; {esc(r['agent'])} &middot; {badge}</span>
            </div>
          </td>
          <td class="col-num resolved-highlight" data-val="{r['score']:.6f}"><strong>{r['score']*100:.1f}%</strong></td>
          <td class="col-num" data-val="{r['almost_resolved']:.6f}">{r['almost_resolved']*100:.0f}%</td>
          <td class="col-num col-cost" data-val="{r['cost']:.4f}">${r['cost']:.2f}</td>
          <td class="col-num col-calls" data-val="{r['calls']}">{r['calls']}</td>
          <td class="col-num" data-val="{r['total_mbt_lines']}">{r['total_mbt_lines']:,} LOC</td>
          <td class="col-num" data-val="{r['n_instances']}">{r['n_instances']}</td>
        </tr>""")

        side_items.append(f"""
        <a class="scatter-side-item" data-idx="{idx}" data-provider="{esc(r['provider'])}" href="{run_href}">
          <span class="scatter-side-rank {rank_cls}">{rank}</span>
          <img src="static/images/{esc(r['logo'])}" alt="{esc(r['provider'])}" class="org-logo">
          <span class="scatter-side-name">
            <span class="model-name">{esc(r['model'])}</span>
            <span class="model-provider">{esc(r['provider'])}</span>
          </span>
          <span class="scatter-side-vals">
            <span class="scatter-side-score">{r['score']*100:.1f}%</span>
            <span class="scatter-side-x" data-cost="${r['cost']:.2f}" data-calls="{r['calls']}" data-tokens="{r['tokens']:,}">${r['cost']:.2f}</span>
          </span>
        </a>""")

        scatter_json.append({
            "model": r["model"],
            "provider": r["provider"],
            "logo": r["logo"],
            "slug": r["slug"],
            "score": r["score"],
            "cost": r["cost"],
            "calls": r["calls"],
            "tokens": r["tokens"],
            "date": r["date_ms"],
            "date_str": r["date_str"],
        })

    if not rows_html:
        rows_html.append("""
        <tr>
          <td colspan="8" style="text-align:center;padding:2.5rem 1rem;color:var(--text-dim,#6b7280)">
            No submissions yet. Follow the <a href="submission-guide/index.html" style="text-decoration:underline;font-weight:600">Submission Guide</a> to submit the first MoonBit evaluation run.
          </td>
        </tr>""")

    # Task cards for the primary run (or benchmark task previews if no submissions yet)
    task_cards = []
    if primary_run:
        for inst in primary_run["instances"]:
            trace_href = f"trace/index.html?run={esc(primary_run['slug'])}&task={esc(inst['task_id'])}"
            task_cards.append(f"""
        <a class="instance-card" href="{trace_href}">
          <div class="instance-card-top">
            <span class="instance-lang">{esc(inst['language'])} &rarr; MoonBit</span>
            <span class="instance-score-pill">{inst['score']*100:.1f}%</span>
          </div>
          <div class="instance-repo">{esc(inst['repo'])}</div>
          <div class="instance-desc">{esc(inst['description'] or inst['task_id'])}</div>
          <div class="instance-card-foot">
            <span>{inst['passed']}/{inst['total']} tests</span>
            <span>${inst['cost']:.2f} &middot; {inst['calls']} calls &middot; {inst['mbt_lines']:,} .mbt LOC</span>
          </div>
        </a>""")
        featured_section = f"""
<section class="container-wide" style="margin-top:2.5rem">
  <div class="section-header">
    <h2 class="section-label">Latest Submission &mdash; {esc(primary_run['model'])}</h2>
    <a class="trace-link" href="run/{esc(primary_run['slug'])}/index.html">Open full run dashboard &rarr;</a>
  </div>
  <div class="mb-card-grid">
    {''.join(task_cards)}
  </div>
</section>
"""
    else:
        for t in all_tasks:
            task_cards.append(f"""
        <a class="instance-card" href="task/{esc(t['id'])}/index.html">
          <div class="instance-card-top">
            <span class="instance-lang">{esc(t['language'])} &rarr; MoonBit</span>
            <span class="instance-score-pill">&mdash;</span>
          </div>
          <div class="instance-repo">{esc(t['repo'])}</div>
          <div class="instance-desc">{esc(t['description'] or t['id'])}</div>
          <div class="instance-card-foot">
            <span>Awaiting submissions</span>
            <span>View task &rarr;</span>
          </div>
        </a>""")
        featured_section = f"""
<section class="container-wide" style="margin-top:2.5rem">
  <div class="section-header">
    <h2 class="section-label">Benchmark Tasks</h2>
    <a class="trace-link" href="submission-guide/index.html">Submit a run &rarr;</a>
  </div>
  <div class="mb-card-grid">
    {''.join(task_cards)}
  </div>
</section>
"""

    body = f"""
<section class="hero">
  <h1 class="hero-title"><span class="accent">./</span>Program<span class="accent">Bench</span> <span class="hero-moonbit">MoonBit</span></h1>
  <p class="hero-subtitle">Rebuilding real-world CLI programs from scratch &mdash; constrained strictly to MoonBit.</p>
  <p class="hero-description">
    Evaluated in offline cleanroom containers (<code>--network none</code>) with only the compiled reference binary and documentation.
    Click any model run or task instance to inspect the full reasoning trace, behavioral test results, and attached MoonBit source artifacts.
  </p>
</section>

<section class="container-wide">
  <div id="view-leaderboard">
    <div class="lb-block">
      <div class="section-header">
        <span class="section-note">{len(all_tasks)} tasks &middot; {len(runs)} run{"s" if len(runs) != 1 else ""} &middot; Language: MoonBit only</span>
        <div class="lb-view-controls">
          <div class="chart-toggle">
            <button class="view-toggle-btn active" data-view="leaderboard">Leaderboard</button>
            <button class="view-toggle-btn" data-view="pareto">Pareto</button>
          </div>
        </div>
      </div>
      <div class="table-wrap">
        <table class="lb-table" style="width:100%">
          <thead>
            <tr>
              <th class="col-rank">#</th>
              <th data-sort="str">Model &amp; Scaffold</th>
              <th class="col-num" data-sort="num">Score</th>
              <th class="col-num" data-sort="num">&ge;95% Pass</th>
              <th class="col-num" data-sort="num">Avg Cost</th>
              <th class="col-num" data-sort="num">Avg Calls</th>
              <th class="col-num" data-sort="num">MoonBit LOC</th>
              <th class="col-num" data-sort="num">Tasks</th>
            </tr>
          </thead>
          <tbody>
            {''.join(rows_html)}
          </tbody>
        </table>
      </div>
      <div class="lb-footnote">
        <span>Click any row to open its full run dashboard, score distribution, traces, and artifacts.</span>
        <span><a href="extended/index.html">Extended visualizations &rarr;</a></span>
      </div>
    </div>
  </div>

  <div id="view-pareto" style="display:none">
    <div class="section-header">
      <span class="section-note">Score vs. Cost / Turns / Output Tokens</span>
      <div class="lb-view-controls">
        <div class="chart-toggle" id="scatterToggle">
          <button class="scatter-toggle-btn active" data-x="cost">Cost</button>
          <button class="scatter-toggle-btn" data-x="calls">Turns</button>
          <button class="scatter-toggle-btn" data-x="tokens">Tokens</button>
        </div>
        <div class="chart-toggle">
          <button class="view-toggle-btn" data-view="leaderboard">Leaderboard</button>
          <button class="view-toggle-btn active" data-view="pareto">Pareto</button>
        </div>
      </div>
    </div>
    <div class="scatter-layout">
      <div class="scatter-main">
        <div class="chart-block">
          <canvas id="scatterChart"></canvas>
        </div>
      </div>
      <aside class="scatter-side">
        <div class="scatter-side-head">
          <span>Model</span>
          <span class="scatter-side-metric">Score / <span id="scatterSideMetric">Cost</span></span>
        </div>
        <div class="scatter-side-list" id="scatterSideList">
          {''.join(side_items)}
        </div>
      </aside>
    </div>
  </div>
</section>

{featured_section}
"""

    extra_scripts = f"""
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.7/dist/chart.umd.min.js"></script>
<script>
document.querySelectorAll('.clickable-row').forEach(function(row) {{
  row.style.cursor = 'pointer';
  row.addEventListener('click', function(e) {{
    if (e.target.closest('a')) return;
    window.location = this.dataset.href;
  }});
}});

(function() {{
  var viewLb = document.getElementById('view-leaderboard');
  var viewPar = document.getElementById('view-pareto');
  var chartBuilt = false;
  var results = {json.dumps(scatter_json)};
  var chart = null;
  var xMode = 'cost';

  function xVal(r) {{ return xMode === 'cost' ? r.cost : (xMode === 'calls' ? r.calls : r.tokens); }}
  function xLabel() {{ return xMode === 'cost' ? 'Average Cost per Task (USD)' : (xMode === 'calls' ? 'Average LLM Calls per Task' : 'Average Output Tokens per Task'); }}

  function frontier() {{
    var sorted = results.slice().sort(function(a, b) {{ return xVal(a) - xVal(b) || b.score - a.score; }});
    var out = [], best = -1;
    sorted.forEach(function(r) {{
      if (r.score > best) {{ out.push({{ x: xVal(r), y: r.score * 100 }}); best = r.score; }}
    }});
    return out;
  }}

  function buildChart() {{
    if (chartBuilt) return;
    chartBuilt = true;
    var isDark = document.documentElement.getAttribute('data-theme') === 'dark';
    var gridColor = isDark ? 'rgba(255,255,255,0.08)' : 'rgba(0,0,0,0.08)';
    var textColor = isDark ? '#b0b8c4' : '#4a5568';
    var canvas = document.getElementById('scatterChart');
    chart = new Chart(canvas, {{
      data: {{
        datasets: [
          {{
            type: 'line',
            label: 'Pareto frontier',
            data: frontier(),
            borderColor: isDark ? '#8d96a3' : '#8492a6',
            borderWidth: 1.5,
            borderDash: [5, 4],
            pointRadius: 0,
            fill: false
          }},
          {{
            type: 'scatter',
            label: 'Runs',
            data: results.map(function(r) {{ return {{ x: xVal(r), y: r.score * 100, _r: r }}; }}),
            backgroundColor: '#10a37f',
            borderColor: '#ffffff',
            borderWidth: 2,
            pointRadius: 9,
            pointHoverRadius: 12
          }}
        ]
      }},
      options: {{
        responsive: true,
        maintainAspectRatio: false,
        onClick: function(e, els) {{
          if (els.length) {{
            var d = chart.data.datasets[els[0].datasetIndex].data[els[0].index];
            if (d && d._r) window.location = 'run/' + d._r.slug + '/index.html';
          }}
        }},
        plugins: {{
          legend: {{ display: false }},
          tooltip: {{
            callbacks: {{
              title: function(items) {{ var d = items[0].raw; return d._r ? d._r.model : 'Pareto'; }},
              label: function(ctx) {{
                var r = ctx.raw._r;
                if (!r) return '';
                return ['Score: ' + (r.score * 100).toFixed(1) + '%', 'Avg Cost: $' + r.cost.toFixed(2), 'Avg Calls: ' + r.calls, 'Avg Out Tokens: ' + r.tokens.toLocaleString()];
              }}
            }}
          }}
        }},
        scales: {{
          x: {{ title: {{ display: true, text: xLabel(), color: textColor }}, ticks: {{ color: textColor }}, grid: {{ color: gridColor }} }},
          y: {{ title: {{ display: true, text: 'Mean Behavioral Test Pass Rate (%)', color: textColor }}, min: 0, max: 100, ticks: {{ color: textColor, callback: function(v) {{ return v + '%'; }} }}, grid: {{ color: gridColor }} }}
        }}
      }}
    }});

    document.querySelectorAll('.scatter-toggle-btn').forEach(function(btn) {{
      btn.addEventListener('click', function() {{
        xMode = btn.dataset.x;
        document.querySelectorAll('.scatter-toggle-btn').forEach(function(b) {{ b.classList.toggle('active', b === btn); }});
        document.getElementById('scatterSideMetric').textContent = btn.textContent;
        document.querySelectorAll('.scatter-side-x').forEach(function(el) {{ el.textContent = el.dataset[xMode]; }});
        chart.data.datasets[0].data = frontier();
        chart.data.datasets[1].data = results.map(function(r) {{ return {{ x: xVal(r), y: r.score * 100, _r: r }}; }});
        chart.options.scales.x.title.text = xLabel();
        chart.update();
      }});
    }});
  }}

  document.querySelectorAll('.view-toggle-btn').forEach(function(btn) {{
    btn.addEventListener('click', function() {{
      var isPar = btn.dataset.view === 'pareto';
      viewLb.style.display = isPar ? 'none' : '';
      viewPar.style.display = isPar ? '' : 'none';
      if (isPar) buildChart();
    }});
  }});
}})();
</script>
"""
    return page_shell("ProgramBench — MoonBit Results", "leaderboard", body, extra_scripts=extra_scripts, root="")


def build_run_page(run: dict[str, Any], rank: int) -> str:
    # Original language -> MoonBit matrix
    orig_langs: dict[str, int] = {}
    for inst in run["instances"]:
        orig_langs[inst["language"]] = orig_langs.get(inst["language"], 0) + 1
    max_cnt = max(orig_langs.values()) if orig_langs else 1
    lang_rows = []
    for lang, cnt in sorted(orig_langs.items()):
        heat = int(round((cnt / max_cnt) * 80))
        lang_rows.append(f"""
        <tr>
          <th><span class="instance-lang">{esc(lang)}</span><span class="language-row-total">{cnt}</span></th>
          <td class="language-heat-cell" style="--heat: {heat}%" title="{esc(lang)} original -> MoonBit solution: {cnt} (100% of row)">
            <span class="language-heat-count">{cnt}</span>
            <span class="language-heat-pct">100%</span>
          </td>
        </tr>""")

    inst_rows = []
    for i, inst in enumerate(run["instances"], 1):
        trace_href = f"../../trace/index.html?run={esc(run['slug'])}&task={esc(inst['task_id'])}"
        task_href = f"../../task/{esc(inst['task_id'])}/index.html"
        tar_href = f"../../data/runs/{esc(run['slug'])}/{esc(inst['task_id'])}/submission.tar.gz"
        inst_rows.append(f"""
        <tr class="clickable-row" data-href="{trace_href}">
          <td class="col-rank">{i}</td>
          <td class="col-model col-repo-cell" data-val="{esc(inst['repo'])}">
            <a class="model-link" href="{task_href}"><span class="model-name repo-name-truncate">{esc(inst['repo'])}</span></a>
            <span class="model-provider repo-desc-truncate">{esc(inst['description'] or inst['task_id'])}</span>
          </td>
          <td class="col-num" data-val="{esc(inst['language'])}"><span class="instance-lang">{esc(inst['language'])} &rarr; MoonBit</span></td>
          <td class="col-num resolved-highlight" data-val="{inst['score']:.6f}">
            <strong>{inst['score']*100:.1f}%</strong>
            <div class="sub-val">{inst['passed']}/{inst['total']}</div>
          </td>
          <td class="col-num col-cost" data-val="{inst['cost']:.4f}">${inst['cost']:.2f}</td>
          <td class="col-num col-calls" data-val="{inst['calls']}">{inst['calls']}</td>
          <td class="col-num" data-val="{inst['mbt_lines']}">{inst['mbt_lines']:,}</td>
          <td class="col-num">
            <a class="trace-link" href="{trace_href}">trace &rarr;</a>
            {f' &middot; <a class="trace-link" href="{tar_href}" download>tar.gz</a>' if inst['has_tar'] else ''}
          </td>
        </tr>""")

    body = f"""
<section class="container page-top">
  <p class="extended-link"><a href="../../index.html">&larr; Back to Leaderboard</a></p>
</section>

<section class="container">
  <div class="model-hero">
    <img src="../../static/images/{esc(run['logo'])}" alt="{esc(run['provider'])}" class="org-logo org-logo-lg">
    <div>
      <h1 class="model-hero-name">{esc(run['model'])}</h1>
      <p class="model-hero-meta">{esc(run['provider'])} &middot; {esc(run['agent'])} &middot; Target: <strong>MoonBit</strong> &middot; Rank #{rank}</p>
    </div>
  </div>
  <div class="model-hero-stats">
    <div class="stat">
      <div class="stat-num">{run['score']*100:.1f}%</div>
      <div class="stat-label">Mean Pass Rate</div>
    </div>
    <div class="stat">
      <div class="stat-num">{run['almost_resolved']*100:.0f}%</div>
      <div class="stat-label">&ge;95% Passed</div>
    </div>
    <div class="stat">
      <div class="stat-num">${run['total_cost']:.2f}</div>
      <div class="stat-label">Total Cost</div>
    </div>
    <div class="stat">
      <div class="stat-num">{run['total_calls']:,}</div>
      <div class="stat-label">Total Calls</div>
    </div>
    <div class="stat">
      <div class="stat-num">{run['total_mbt_lines']:,}</div>
      <div class="stat-label">MoonBit LOC</div>
    </div>
  </div>
</section>

<section class="container">
  <div class="section-header">
    <h2 class="section-label">Score (Behavioral Test Pass Rate) Distribution</h2>
    <div class="chart-toggle">
      <button class="chart-toggle-btn active" data-mode="histogram">Histogram</button>
      <button class="chart-toggle-btn" data-mode="cumulative">Cumulative</button>
    </div>
  </div>
  <div class="chart-block">
    <canvas id="histogramChart"></canvas>
    <canvas id="cumulativeChart" style="display:none"></canvas>
  </div>
</section>

<section class="container language-heatmap-section">
  <div class="section-header">
    <h2 class="section-label">Original vs. Solution Language</h2>
    <span class="section-note">{run['n_instances']} solutions &middot; Constrained strictly to MoonBit</span>
  </div>
  <div class="language-heatmap-wrap">
    <table class="language-heatmap">
      <thead>
        <tr>
          <th class="language-axis-corner">Original <span>&darr;</span> / Solution <span>&rarr;</span></th>
          <th><span class="instance-lang">MoonBit</span></th>
        </tr>
      </thead>
      <tbody>
        {''.join(lang_rows)}
      </tbody>
    </table>
  </div>
</section>

<section class="container-wide">
  <div class="section-header">
    <h2 class="section-label">Per-Instance Results</h2>
    <span class="section-note">{run['n_instances']} instances &middot; click any row for trace, tests &amp; MoonBit source</span>
  </div>
  <div class="table-wrap">
    <table class="lb-table" style="width:100%">
      <thead>
        <tr>
          <th class="col-rank">#</th>
          <th data-sort="str">Repository</th>
          <th class="col-num" data-sort="str">Migration</th>
          <th class="col-num" data-sort="num">Score</th>
          <th class="col-num" data-sort="num">Cost</th>
          <th class="col-num" data-sort="num">Calls</th>
          <th class="col-num" data-sort="num">.mbt LOC</th>
          <th class="col-num">Artifacts</th>
        </tr>
      </thead>
      <tbody>
        {''.join(inst_rows)}
      </tbody>
    </table>
  </div>
</section>
"""

    extra_scripts = f"""
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.7/dist/chart.umd.min.js"></script>
<script>
document.querySelectorAll('.clickable-row').forEach(function(row) {{
  row.style.cursor = 'pointer';
  row.addEventListener('click', function(e) {{
    if (e.target.closest('a')) return;
    window.location = this.dataset.href;
  }});
}});

(function() {{
  var hist = {json.dumps(run['histogram'])};
  var cum = {json.dumps(run['cumulative'])};
  var isDark = document.documentElement.getAttribute('data-theme') === 'dark';
  var gridColor = isDark ? 'rgba(255,255,255,0.08)' : 'rgba(0,0,0,0.08)';
  var textColor = isDark ? '#b0b8c4' : '#4a5568';
  var barColor = isDark ? 'rgba(59, 130, 246, 0.45)' : 'rgba(26, 92, 255, 0.35)';
  var lineColor = isDark ? '#3b82f6' : '#1a5cff';

  var histCanvas = document.getElementById('histogramChart');
  var cumCanvas = document.getElementById('cumulativeChart');

  new Chart(histCanvas, {{
    type: 'bar',
    data: {{ labels: hist.labels, datasets: [{{ data: hist.data, backgroundColor: barColor, borderRadius: 3 }}] }},
    options: {{
      responsive: true, maintainAspectRatio: false,
      plugins: {{ legend: {{ display: false }}, tooltip: {{ callbacks: {{ label: function(c) {{ return c.raw.toFixed(1) + '% of instances'; }} }} }} }},
      scales: {{
        x: {{ title: {{ display: true, text: '% Behavioral Tests Passed', color: textColor }}, ticks: {{ color: textColor, maxRotation: 45, minRotation: 45 }}, grid: {{ display: false }} }},
        y: {{ title: {{ display: true, text: '% of Instances', color: textColor }}, min: 0, ticks: {{ color: textColor, callback: function(v) {{ return v + '%'; }} }}, grid: {{ color: gridColor }} }}
      }}
    }}
  }});

  new Chart(cumCanvas, {{
    type: 'line',
    data: {{ labels: cum.thresholds, datasets: [{{ data: cum.data, borderColor: lineColor, borderWidth: 2, pointRadius: 0, stepped: 'before', fill: false }}] }},
    options: {{
      responsive: true, maintainAspectRatio: false,
      interaction: {{ mode: 'index', intersect: false }},
      plugins: {{ legend: {{ display: false }}, tooltip: {{ callbacks: {{ title: function(i) {{ return 'Threshold: ' + i[0].label + '%'; }}, label: function(c) {{ return c.raw.toFixed(1) + '% of instances'; }} }} }} }},
      scales: {{
        x: {{ title: {{ display: true, text: '% Behavioral Tests Pass Threshold', color: textColor }}, ticks: {{ color: textColor, maxTicksLimit: 11, callback: function(v) {{ return v + '%'; }} }}, grid: {{ color: gridColor }} }},
        y: {{ title: {{ display: true, text: '% of Instances Exceeding Threshold', color: textColor }}, min: 0, max: 100, ticks: {{ color: textColor, callback: function(v) {{ return v + '%'; }} }}, grid: {{ color: gridColor }} }}
      }}
    }}
  }});

  document.querySelectorAll('.chart-toggle-btn').forEach(function(btn) {{
    btn.addEventListener('click', function() {{
      var mode = btn.dataset.mode;
      document.querySelectorAll('.chart-toggle-btn').forEach(function(b) {{ b.classList.toggle('active', b === btn); }});
      histCanvas.style.display = mode === 'histogram' ? '' : 'none';
      cumCanvas.style.display = mode === 'cumulative' ? '' : 'none';
    }});
  }});
}})();
</script>
"""
    return page_shell(f"{run['model']} | ProgramBench MoonBit", "leaderboard", body, extra_scripts=extra_scripts, root="../../")


def build_task_page(task: dict[str, Any], runs: list[dict[str, Any]]) -> str:
    rows = []
    scatter = []
    for r in sorted(runs, key=lambda x: -next((i["score"] for i in x["instances"] if i["task_id"] == task["id"]), -1)):
        inst = next((i for i in r["instances"] if i["task_id"] == task["id"]), None)
        if not inst:
            continue
        trace_href = f"../../trace/index.html?run={esc(r['slug'])}&task={esc(task['id'])}"
        tar_href = f"../../data/runs/{esc(r['slug'])}/{esc(task['id'])}/submission.tar.gz"
        rows.append(f"""
        <tr class="clickable-row" data-href="{trace_href}">
          <td class="col-rank">{len(rows)+1}</td>
          <td class="col-model" data-val="{esc(r['model'])}">
            <img src="../../static/images/{esc(r['logo'])}" class="org-logo" alt="">
            <div>
              <a class="model-link" href="../../run/{esc(r['slug'])}/index.html"><span class="model-name">{esc(r['model'])}</span></a>
              <span class="model-provider">{esc(r['provider'])} &middot; {esc(r['agent'])}</span>
            </div>
          </td>
          <td class="col-num resolved-highlight" data-val="{inst['score']:.6f}"><strong>{inst['score']*100:.1f}%</strong> <span class="sub-val">({inst['passed']}/{inst['total']})</span></td>
          <td class="col-num col-cost" data-val="{inst['cost']:.4f}">${inst['cost']:.2f}</td>
          <td class="col-num col-calls" data-val="{inst['calls']}">{inst['calls']}</td>
          <td class="col-num" data-val="{inst['mbt_lines']}">{inst['mbt_lines']:,}</td>
          <td class="col-num">
            <a class="trace-link" href="{trace_href}">trace &rarr;</a>
            {f' &middot; <a class="trace-link" href="{tar_href}" download>tar.gz</a>' if inst['has_tar'] else ''}
          </td>
        </tr>""")
        scatter.append({"model": r["model"], "slug": r["slug"], "score": inst["score"], "cost": inst["cost"], "calls": inst["calls"], "tokens": inst["output_tokens"]})

    body = f"""
<section class="container page-top">
  <p class="extended-link"><a href="../../tasks/index.html">&larr; All tasks</a></p>
</section>
<section class="container">
  <h1 class="model-hero-name">{esc(task['repo'])}</h1>
  <p class="model-hero-meta"><code>{esc(task['id'])}</code> &middot; Original: <span class="instance-lang">{esc(task['language'])}</span> &rarr; Target: <span class="instance-lang">MoonBit</span></p>
  <p style="margin-top:.5rem;color:var(--text-secondary)">{esc(task['description'])}</p>
</section>
<section class="container" style="margin-top:1.5rem">
  <div class="section-header"><h2 class="section-label">Results by Model (Score vs. Cost)</h2></div>
  <div class="chart-block"><canvas id="taskScatter"></canvas></div>
</section>
<section class="container-wide" style="margin-top:2rem">
  <div class="section-header"><h2 class="section-label">Per-Model Results</h2></div>
  <div class="table-wrap">
    <table class="lb-table" style="width:100%">
      <thead>
        <tr>
          <th class="col-rank">#</th>
          <th data-sort="str">Model</th>
          <th class="col-num" data-sort="num">Score</th>
          <th class="col-num" data-sort="num">Cost</th>
          <th class="col-num" data-sort="num">Calls</th>
          <th class="col-num" data-sort="num">.mbt LOC</th>
          <th class="col-num">Artifacts</th>
        </tr>
      </thead>
      <tbody>{''.join(rows)}</tbody>
    </table>
  </div>
</section>
"""
    extra_scripts = f"""
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.7/dist/chart.umd.min.js"></script>
<script>
document.querySelectorAll('.clickable-row').forEach(function(row) {{
  row.style.cursor = 'pointer';
  row.addEventListener('click', function(e) {{ if (!e.target.closest('a')) window.location = this.dataset.href; }});
}});
(function() {{
  var pts = {json.dumps(scatter)};
  var isDark = document.documentElement.getAttribute('data-theme') === 'dark';
  var textColor = isDark ? '#b0b8c4' : '#4a5568';
  var gridColor = isDark ? 'rgba(255,255,255,0.08)' : 'rgba(0,0,0,0.08)';
  new Chart(document.getElementById('taskScatter'), {{
    type: 'scatter',
    data: {{ datasets: [{{ data: pts.map(function(p) {{ return {{ x: p.cost, y: p.score * 100, _p: p }}; }}), backgroundColor: '#1a5cff', pointRadius: 8, pointHoverRadius: 11 }}] }},
    options: {{
      responsive: true, maintainAspectRatio: false,
      onClick: function(e, els) {{
        if (els.length) {{
          var p = pts[els[0].index];
          window.location = '../../trace/index.html?run=' + encodeURIComponent(p.slug) + '&task=' + encodeURIComponent({json.dumps(task['id'])});
        }}
      }},
      plugins: {{ legend: {{ display: false }}, tooltip: {{ callbacks: {{ label: function(c) {{ var p = c.raw._p; return p.model + ': ' + (p.score*100).toFixed(1) + '% ($' + p.cost.toFixed(2) + ', ' + p.calls + ' calls)'; }} }} }} }},
      scales: {{
        x: {{ title: {{ display: true, text: 'Task Cost (USD)', color: textColor }}, ticks: {{ color: textColor }}, grid: {{ color: gridColor }} }},
        y: {{ title: {{ display: true, text: 'Behavioral Tests Passed (%)', color: textColor }}, min: 0, max: 100, ticks: {{ color: textColor, callback: function(v) {{ return v + '%'; }} }}, grid: {{ color: gridColor }} }}
      }}
    }}
  }});
}})();
</script>
"""
    return page_shell(f"{task['repo']} | ProgramBench MoonBit", "tasks", body, extra_scripts=extra_scripts, root="../../")


def build_heatmap_and_extended(runs: list[dict[str, Any]], all_tasks: list[dict[str, Any]], mode: str) -> str:
    sorted_runs = sorted(runs, key=lambda r: -r["score"])
    hm = {
        "models": [r["model"] for r in sorted_runs],
        "slugs": [r["slug"] for r in sorted_runs],
        "tasks": [{"id": t["id"], "repo": t["repo"], "lang": t["language"]} for t in all_tasks],
        "matrix": [
            [next((i["score"] for i in r["instances"] if i["task_id"] == t["id"]), None) for t in all_tasks]
            for r in sorted_runs
        ],
    }

    if mode == "tasks":
        task_rows = []
        for idx, t in enumerate(all_tasks, 1):
            scores = [next((i["score"] for i in r["instances"] if i["task_id"] == t["id"]), None) for r in sorted_runs]
            valid = [s for s in scores if s is not None]
            best = max(valid) if valid else 0.0
            avg = (sum(valid) / len(valid)) if valid else 0.0
            task_rows.append(f"""
            <tr class="clickable-row" data-href="../task/{esc(t['id'])}/index.html">
              <td class="col-rank">{idx}</td>
              <td class="col-model" data-val="{esc(t['repo'])}"><a class="model-link" href="../task/{esc(t['id'])}/index.html"><span class="model-name">{esc(t['repo'])}</span></a><span class="model-provider">{esc(t['description'])}</span></td>
              <td class="col-num" data-val="{esc(t['language'])}"><span class="instance-lang">{esc(t['language'])} &rarr; MoonBit</span></td>
              <td class="col-num resolved-highlight" data-val="{best:.6f}">{best*100:.1f}%</td>
              <td class="col-num" data-val="{avg:.6f}">{avg*100:.1f}%</td>
            </tr>""")

        body = f"""
<section class="container page-top">
  <h1 class="model-hero-name">Task Instances</h1>
  <p class="model-hero-meta">{len(all_tasks)} tasks evaluated in MoonBit &middot; click any cell to jump directly to its trace</p>
</section>
<section class="container-wide" style="margin-top:1.5rem">
  <div class="section-header"><h2 class="section-label">Score by Model &times; Task</h2></div>
  <div class="heatmap-wrap"><canvas id="heatmapCanvas"></canvas><div id="heatmapTooltip" class="heatmap-tooltip"></div></div>
</section>
<section class="container-wide" style="margin-top:2rem">
  <div class="table-wrap">
    <table class="lb-table" style="width:100%">
      <thead>
        <tr>
          <th class="col-rank">#</th>
          <th data-sort="str">Repository</th>
          <th class="col-num" data-sort="str">Migration</th>
          <th class="col-num" data-sort="num">Best Score</th>
          <th class="col-num" data-sort="num">Mean Score</th>
        </tr>
      </thead>
      <tbody>{''.join(task_rows)}</tbody>
    </table>
  </div>
</section>
"""
        extra_scripts = f"""
<script>
document.querySelectorAll('.clickable-row').forEach(function(row) {{
  row.style.cursor = 'pointer';
  row.addEventListener('click', function(e) {{ if (!e.target.closest('a')) window.location = this.dataset.href; }});
}});
{heatmap_script(hm, "../")}
</script>
"""
        return page_shell("Tasks | ProgramBench MoonBit", "tasks", body, extra_scripts=extra_scripts, root="../")

    # Extended page: Heatmap + Multi-model cumulative + Head-to-head comparison
    cum_data = {
        "thresholds": list(range(0, 101)),
        "series": [{"model": r["model"], "slug": r["slug"], "data": r["cumulative"]["data"]} for r in sorted_runs],
    }
    cmp_data = {
        "models": [{"slug": r["slug"], "name": r["model"]} for r in sorted_runs],
        "points": [
            {
                "id": t["id"],
                "repo": t["repo"],
                "lang": t["language"],
                "scores": {
                    r["slug"]: round(i["score"] * 100.0, 2)
                    for r in sorted_runs
                    for i in r["instances"]
                    if i["task_id"] == t["id"]
                },
            }
            for t in all_tasks
        ],
    }

    body = f"""
<section class="container page-top">
  <h1 class="model-hero-name">Extended Results</h1>
  <p class="model-hero-meta">Cross-run visualizations across all MoonBit evaluations ({len(sorted_runs)} run{"s" if len(sorted_runs)!=1 else ""}, {len(all_tasks)} tasks)</p>
</section>

<section class="container-wide" style="margin-top:1.5rem">
  <div class="section-header"><h2 class="section-label">Score by Model &times; Task</h2><span class="section-note">Click any cell to open that run&rsquo;s trace</span></div>
  <div class="heatmap-wrap"><canvas id="heatmapCanvas"></canvas><div id="heatmapTooltip" class="heatmap-tooltip"></div></div>
</section>

<section class="container" style="margin-top:2rem">
  <div class="section-header"><h2 class="section-label">Behavioral Test Pass Rate Distribution (Cumulative)</h2></div>
  <div class="chart-block"><canvas id="thresholdChart"></canvas></div>
</section>

<section class="container" style="margin-top:2rem">
  <div class="section-header">
    <h2 class="section-label">Head-to-Head Model Comparison</h2>
    <div class="cmp-controls">
      <select id="cmpModelX" class="cmp-select"></select>
      <button id="cmpSwap" class="carousel-btn" title="Swap axes">&harr;</button>
      <select id="cmpModelY" class="cmp-select"></select>
    </div>
  </div>
  <div class="chart-block"><canvas id="comparisonChart"></canvas></div>
</section>
"""

    extra_scripts = f"""
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.7/dist/chart.umd.min.js"></script>
<script>
{heatmap_script(hm, "../")}
(function() {{
  var chartData = {json.dumps(cum_data)};
  var COLORS = ['#3b82f6', '#ef4444', '#10b981', '#f59e0b', '#8b5cf6', '#ec4899'];
  var isDark = document.documentElement.getAttribute('data-theme') === 'dark';
  var gridColor = isDark ? 'rgba(255,255,255,0.08)' : 'rgba(0,0,0,0.08)';
  var textColor = isDark ? '#b0b8c4' : '#4a5568';
  new Chart(document.getElementById('thresholdChart'), {{
    type: 'line',
    data: {{
      labels: chartData.thresholds,
      datasets: chartData.series.map(function(s, i) {{
        var c = COLORS[i % COLORS.length];
        return {{ label: s.model, data: s.data, borderColor: c, backgroundColor: c, borderWidth: 2, pointRadius: 0, stepped: 'before', fill: false }};
      }})
    }},
    options: {{
      responsive: true, maintainAspectRatio: false,
      interaction: {{ mode: 'index', intersect: false }},
      plugins: {{ legend: {{ position: 'bottom', labels: {{ color: textColor }} }} }},
      scales: {{
        x: {{ title: {{ display: true, text: '% Behavioral Tests Pass Threshold', color: textColor }}, ticks: {{ color: textColor, maxTicksLimit: 11, callback: function(v) {{ return v + '%'; }} }}, grid: {{ color: gridColor }} }},
        y: {{ title: {{ display: true, text: '% of Instances Exceeding Threshold', color: textColor }}, min: 0, max: 100, ticks: {{ color: textColor, callback: function(v) {{ return v + '%'; }} }}, grid: {{ color: gridColor }} }}
      }}
    }}
  }});

  var cmpData = {json.dumps(cmp_data)};
  var selX = document.getElementById('cmpModelX');
  var selY = document.getElementById('cmpModelY');
  cmpData.models.forEach(function(m) {{
    selX.appendChild(new Option(m.name, m.slug));
    selY.appendChild(new Option(m.name, m.slug));
  }});
  if (cmpData.models.length >= 2) {{ selX.value = cmpData.models[0].slug; selY.value = cmpData.models[1].slug; }}

  function ds() {{
    var sx = selX.value, sy = selY.value, out = [];
    cmpData.points.forEach(function(p) {{
      if (p.scores[sx] != null && p.scores[sy] != null) out.push({{ x: p.scores[sx], y: p.scores[sy], id: p.id, repo: p.repo }});
    }});
    return out;
  }}
  function mName(slug) {{ var m = cmpData.models.find(function(x) {{ return x.slug === slug; }}); return m ? m.name : slug; }}

  var diag = {{
    id: 'diag',
    afterDraw: function(ch) {{
      var xs = ch.scales.x, ys = ch.scales.y, ctx = ch.ctx;
      ctx.save(); ctx.beginPath(); ctx.setLineDash([6,4]);
      ctx.strokeStyle = isDark ? 'rgba(255,255,255,0.25)' : 'rgba(0,0,0,0.2)';
      ctx.moveTo(xs.getPixelForValue(0), ys.getPixelForValue(0));
      ctx.lineTo(xs.getPixelForValue(100), ys.getPixelForValue(100));
      ctx.stroke(); ctx.restore();
    }}
  }};
  var cmpChart = new Chart(document.getElementById('comparisonChart'), {{
    type: 'scatter',
    plugins: [diag],
    data: {{ datasets: [{{ data: ds(), backgroundColor: 'rgba(26,92,255,0.75)', pointRadius: 7, pointHoverRadius: 9 }}] }},
    options: {{
      responsive: true, maintainAspectRatio: false,
      onClick: function(e, els) {{ if (els.length) window.location = '../task/' + cmpChart.data.datasets[0].data[els[0].index].id + '/index.html'; }},
      plugins: {{ legend: {{ display: false }}, tooltip: {{ callbacks: {{ title: function(i) {{ return i[0].raw.repo; }}, label: function(c) {{ return [mName(selX.value) + ': ' + c.raw.x + '%', mName(selY.value) + ': ' + c.raw.y + '%']; }} }} }} }},
      scales: {{
        x: {{ min: 0, max: 100, title: {{ display: true, text: mName(selX.value), color: textColor }}, ticks: {{ color: textColor, callback: function(v) {{ return v + '%'; }} }}, grid: {{ color: gridColor }} }},
        y: {{ min: 0, max: 100, title: {{ display: true, text: mName(selY.value), color: textColor }}, ticks: {{ color: textColor, callback: function(v) {{ return v + '%'; }} }}, grid: {{ color: gridColor }} }}
      }}
    }}
  }});
  function refresh() {{
    cmpChart.data.datasets[0].data = ds();
    cmpChart.options.scales.x.title.text = mName(selX.value);
    cmpChart.options.scales.y.title.text = mName(selY.value);
    cmpChart.update();
  }}
  selX.addEventListener('change', refresh);
  selY.addEventListener('change', refresh);
  document.getElementById('cmpSwap').addEventListener('click', function() {{ var t = selX.value; selX.value = selY.value; selY.value = t; refresh(); }});
}})();
</script>
"""
    return page_shell("Extended Results | ProgramBench MoonBit", "extended", body, extra_scripts=extra_scripts, root="../")


def heatmap_script(hm: dict[str, Any], root: str) -> str:
    return f"""
(function() {{
  var hm = {json.dumps(hm)};
  var canvas = document.getElementById('heatmapCanvas');
  var ctx = canvas.getContext('2d');
  var tooltip = document.getElementById('heatmapTooltip');
  var isDark = document.documentElement.getAttribute('data-theme') === 'dark';
  var nModels = hm.models.length, nTasks = hm.tasks.length;
  var leftMargin = 240, cellH = 36, topMargin = 48, dpr = window.devicePixelRatio || 1;
  var containerW = Math.max(640, canvas.parentElement.clientWidth || 860);
  var cellW = Math.max(64, (containerW - leftMargin - 16) / Math.max(1, nTasks));
  var totalW = leftMargin + nTasks * cellW + 16;
  var totalH = topMargin + nModels * cellH + 12;
  canvas.width = totalW * dpr; canvas.height = totalH * dpr;
  canvas.style.width = totalW + 'px'; canvas.style.height = totalH + 'px';
  ctx.scale(dpr, dpr);

  var stops = isDark
    ? [[0,[26,34,51]],[0.25,[30,58,95]],[0.5,[45,106,159]],[0.75,[59,143,212]],[1,[91,181,255]]]
    : [[0,[247,247,247]],[0.25,[209,229,240]],[0.5,[107,174,214]],[0.75,[46,94,170]],[1,[8,81,156]]];
  function colorFor(score) {{
    if (score == null) return isDark ? '#222c3a' : '#eeeeee';
    for (var i = 1; i < stops.length; i++) {{
      if (score <= stops[i][0]) {{
        var t = (score - stops[i-1][0]) / (stops[i][0] - stops[i-1][0]);
        var c0 = stops[i-1][1], c1 = stops[i][1];
        return 'rgb(' + Math.round(c0[0]+t*(c1[0]-c0[0])) + ',' + Math.round(c0[1]+t*(c1[1]-c0[1])) + ',' + Math.round(c0[2]+t*(c1[2]-c0[2])) + ')';
      }}
    }}
    return 'rgb(' + stops[stops.length-1][1].join(',') + ')';
  }}
  var textColor = isDark ? '#b0b8c4' : '#4a5568';
  ctx.font = '11px Inter, sans-serif'; ctx.fillStyle = textColor; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
  for (var j = 0; j < nTasks; j++) {{
    var shortName = hm.tasks[j].repo.split('/').pop();
    ctx.fillText(shortName, leftMargin + j * cellW + cellW / 2, topMargin - 16);
  }}
  ctx.textAlign = 'right';
  for (var i = 0; i < nModels; i++) {{
    ctx.fillText(hm.models[i], leftMargin - 10, topMargin + i * cellH + cellH / 2);
  }}
  for (var i = 0; i < nModels; i++) {{
    for (var j = 0; j < nTasks; j++) {{
      var sc = hm.matrix[i][j];
      ctx.fillStyle = colorFor(sc);
      ctx.fillRect(leftMargin + j * cellW, topMargin + i * cellH, cellW - 3, cellH - 3);
      if (sc != null) {{
        ctx.fillStyle = sc > 0.55 ? '#ffffff' : (isDark ? '#e4e8ee' : '#1a202c');
        ctx.font = '600 11px JetBrains Mono, monospace';
        ctx.textAlign = 'center';
        ctx.fillText((sc * 100).toFixed(1) + '%', leftMargin + j * cellW + (cellW - 3) / 2, topMargin + i * cellH + (cellH - 3) / 2);
      }}
    }}
  }}
  canvas.addEventListener('mousemove', function(e) {{
    var r = canvas.getBoundingClientRect();
    var col = Math.floor((e.clientX - r.left - leftMargin) / cellW);
    var row = Math.floor((e.clientY - r.top - topMargin) / cellH);
    if (col >= 0 && col < nTasks && row >= 0 && row < nModels) {{
      var sc = hm.matrix[row][col], t = hm.tasks[col];
      tooltip.innerHTML = '<strong>' + hm.models[row] + '</strong><br>' + t.repo + ' (' + t.lang + ' &rarr; MoonBit)<br>Score: ' + (sc != null ? (sc*100).toFixed(1)+'%' : 'n/a');
      tooltip.style.display = 'block';
      tooltip.style.left = (e.clientX + 12) + 'px';
      tooltip.style.top = (e.clientY - 10) + 'px';
      canvas.style.cursor = 'pointer';
    }} else {{ tooltip.style.display = 'none'; canvas.style.cursor = 'default'; }}
  }});
  canvas.addEventListener('mouseleave', function() {{ tooltip.style.display = 'none'; }});
  canvas.addEventListener('click', function(e) {{
    var r = canvas.getBoundingClientRect();
    var col = Math.floor((e.clientX - r.left - leftMargin) / cellW);
    var row = Math.floor((e.clientY - r.top - topMargin) / cellH);
    if (col >= 0 && col < nTasks && row >= 0 && row < nModels) {{
      window.location = '{root}trace/index.html?run=' + encodeURIComponent(hm.slugs[row]) + '&task=' + encodeURIComponent(hm.tasks[col].id);
    }}
  }});
}})();
"""


def build_trace_page() -> str:
    body = """
<section class="container-full tv-top">
  <p class="extended-link" id="tvCrumbs"><a href="../index.html">Leaderboard</a></p>
</section>

<div class="tv-layout container-full">
  <aside class="tv-side" id="tvSide">
    <div class="tv-side-inner"><div class="tv-skeleton">Loading trace&hellip;</div></div>
  </aside>

  <main class="tv-main">
    <div class="tv-tabs" id="tvTabs" hidden>
      <button class="tv-tab is-active" data-tab="trace">Run trace</button>
      <button class="tv-tab" data-tab="tests">Tests</button>
      <button class="tv-tab" data-tab="artifacts">Artifacts (MoonBit)</button>
      <button class="tv-tab" data-tab="prompt">Task prompt</button>
    </div>

    <div class="tv-panel" data-panel="trace">
      <div class="tv-toolbar" id="tvToolbar" hidden>
        <span class="tv-toolbar-meta" id="tvTurnMeta"></span>
        <div class="tv-toolbar-right">
          <div class="tv-seg" role="group" aria-label="Output detail">
            <button class="tv-seg-btn is-active" data-density="focus">Focus</button>
            <button class="tv-seg-btn" data-density="full">Full</button>
          </div>
          <label class="tv-jump">
            <span>&rarr;</span>
            <input id="tvJump" type="text" inputmode="numeric" placeholder="turn #" aria-label="Jump to turn">
          </label>
        </div>
      </div>
      <div id="tvTimeline" class="tv-timeline">
        <div class="tv-skeleton">Loading trajectory&hellip;</div>
      </div>
    </div>

    <div class="tv-panel tv-hidden" data-panel="tests">
      <div id="tvTests" class="tv-tests"></div>
    </div>

    <div class="tv-panel tv-hidden" data-panel="artifacts">
      <div id="tvArtifacts" class="tv-artifacts"></div>
    </div>

    <div class="tv-panel tv-hidden" data-panel="prompt">
      <div id="tvPrompt" class="tv-prompt"></div>
    </div>
  </main>

  <aside class="tv-rail" id="tvRail"></aside>
</div>
"""
    extra_head = '<link rel="stylesheet" href="../static/css/trace.css">'
    extra_scripts = """
<script>
var TRACE_INDEX_URL = "../trace/index.json";
var DATA_BASE_URL = "../data/runs/";
var ROOT_URL = "../";
</script>
<script src="../static/js/trace_view_local.js"></script>
"""
    return page_shell("Trace | ProgramBench MoonBit", "", body, extra_head=extra_head, extra_scripts=extra_scripts, root="../")


def build_submission_guide_page() -> str:
    body = """
<article class="container page-top post">
<h1 class="page-title">Submission Guide</h1>
<div class="post-body">
<p>Use Python 3.10+ and install <code>pip install -r requirements.txt</code>.
The lifecycle uses the pinned ProgramBench implementation, with the MoonBit registry destination.</p>
<pre><code>python scripts/submit.py package path/to/my-run --upload-to my-hf-org
# Fill in submission.yaml and README.md, replacing TODO metadata.
python scripts/submit.py verify path/to/my-run
python scripts/submit.py publish path/to/my-run --owner my-github-org
python scripts/submit.py register path/to/my-run --dry-run
python scripts/submit.py register path/to/my-run</code></pre>
<h2>Files and destinations</h2>
<ul>
<li>Your public GitHub repo: manifest, README, light evals, trajectories, stats and pointers.</li>
<li>Public HuggingFace dataset: solution tarballs and heavy eval logs. A bare org uses
<code>org/run-name</code>; <code>org/dataset</code> selects an exact dataset.
Uploads leave <code>.url</code> and <code>.sha256</code> sidecars. Use
<code>--overwrite</code> when replacing existing remote files.</li>
<li><a href="https://github.com/SalmonAI99/moonBench-submissions">MoonBit registry</a>:
only <code>submissions/run-name/{pointer.yaml,submission.yaml,_stats/*.json}</code>.</li>
<li>Pages: generated site and trace index. Traces load from the source repo at the pinned commit.</li>
</ul>
<h2>Formats and scoring</h2>
<p>Packaging writes the upstream manifest and <code>_stats/score.json</code>, a map
of instance IDs to <code>{"branch/test": true}</code> maps. Filtering follows the
upstream task catalog; unattempted tasks count as zero in headline scores.</p>
<p>Heavy logs use <code>{"log": [...], "failures": {"branch/test": {"message": ..., "text": ...}}}</code>.
The split is lossless; <code>python scripts/submit.py recombine path/to/my-run</code> reverses it.</p>
<p>Cost/calls/tokens stats and reproducible scripts are optional, submitter-provided
instance maps in <code>_stats/</code> and scripts in <code>_scripts/</code>.
Packaging does not generate them or the optional viewer extension <code>artifacts.json</code>.</p>
<h2>Verification and registration</h2>
<p>Tier-0 recomputes tests from evals. <code>verify --tier1</code> resolves artifacts
and re-runs evaluation in Docker. MoonBit-only compliance requires separate review.</p>
<p>Publish all changes before registering. Registration pins an immutable commit and
opens a PR, using a fork if needed. No <code>--pr</code> flag is needed.
<code>--registry</code> selects a remote registry URL, not a local checkout.
Without gh, the prepared clone and manual instructions are retained.</p>
</div></article>
"""
    return page_shell("Submission Guide | ProgramBench MoonBit", "submit", body, root="../")


def _parse_github_raw_base(pointer: dict[str, Any]) -> str | None:
    """Convert pointer.yaml {source, commit} to a raw.githubusercontent.com base URL."""
    source = str(pointer.get("source") or "").strip()
    commit = str(pointer.get("commit") or "").strip()
    if not re.fullmatch(r"[0-9a-fA-F]{40}", commit):
        raise ValueError("pointer.yaml must pin a full commit SHA")
    m = re.match(r"^https?://github\.com/([^/]+/[^/]+?)(?:\.git)?/?$", source)
    if not m:
        return None
    return f"https://raw.githubusercontent.com/{m.group(1)}/{commit}/"


def load_submission_manifest(sub_dir: Path) -> dict[str, Any]:
    meta_yaml = sub_dir / "submission.yaml"
    if meta_yaml.exists():
        data = load_yaml(meta_yaml.read_text(encoding="utf-8"))
    elif (sub_dir / "submission.json").exists():
        data = json.loads((sub_dir / "submission.json").read_text(encoding="utf-8"))
    else:
        data = {}

    ptr_yaml = sub_dir / "pointer.yaml"
    if ptr_yaml.exists():
        data["_pointer"] = load_yaml(ptr_yaml.read_text(encoding="utf-8"))
    return data


def ingest_registry_entry(
    sub_dir: Path,
    catalog: dict[str, dict[str, str]],
    out_artifacts_dir: Path,
    link_mode: str = "copy",
) -> dict[str, Any]:
    """Ingest a submissions/<id>/ entry.

    Supports both:
      1. Pure registry entry (pointer.yaml + submission.yaml + _stats/*.json):
         scores/cost/calls/tokens/languages come from _stats/, and the Trace Viewer
         fetches *.traj.json / *.eval.json / submission.tar.gz.url at view time from
         raw.githubusercontent.com using pointer.yaml.
      2. Local-artifact entry (when <task_id>/*.eval.json or *.traj.json also exist
         inside submissions/<id>/): copies them to dist/data/runs/<slug>/<tid>/.
    """
    sub_meta = load_submission_manifest(sub_dir)
    has_local_tasks = any(
        c.is_dir() and not c.name.startswith(("_", "."))
        and ((c / f"{c.name}.eval.json").exists() or (c / f"{c.name}.traj.json").exists())
        for c in sub_dir.iterdir()
    )
    if has_local_tasks:
        run_obj = ingest_run(
            sub_dir,
            slug=sub_meta.get("submission_id") or sub_dir.name,
            label=None,
            catalog=catalog,
            out_artifacts_dir=out_artifacts_dir,
            link_mode=link_mode,
            submission_meta=sub_meta,
        )
        ptr = sub_meta.get("_pointer") or {}
        if ptr:
            run_obj["pointer"] = ptr
            run_obj["remote_base_url"] = _parse_github_raw_base(ptr)
        return run_obj

    # Pure registry entry (pointer.yaml + submission.yaml + _stats/)
    meta_sys = sub_meta.get("system") or {}
    ptr = sub_meta.get("_pointer") or {}
    run_slug = sub_meta.get("submission_id") or sub_dir.name
    stats_dir = sub_dir / "_stats"
    score_map = json.loads((stats_dir / "score.json").read_text(encoding="utf-8"))
    cost_map = json.loads((stats_dir / "cost.json").read_text(encoding="utf-8")) if (stats_dir / "cost.json").exists() else {}
    calls_map = json.loads((stats_dir / "calls.json").read_text(encoding="utf-8")) if (stats_dir / "calls.json").exists() else {}
    tokens_map = json.loads((stats_dir / "tokens.json").read_text(encoding="utf-8")) if (stats_dir / "tokens.json").exists() else {}
    lang_map = json.loads((stats_dir / "languages.json").read_text(encoding="utf-8")) if (stats_dir / "languages.json").exists() else {}

    instances: list[dict[str, Any]] = []
    for tid, raw_val in sorted(score_map.items()):
        task_meta = infer_task_meta(tid, catalog)
        if isinstance(raw_val, dict):
            total = len(raw_val)
            passed = sum(1 for v in raw_val.values() if v)
            score = (passed / total) if total > 0 else 0.0
        else:
            score = float(raw_val)
            passed = 1 if score >= 1.0 else 0
            total = 1

        lang_counts = lang_map.get(tid) or {}
        mbt_lines = int(lang_counts.get("MoonBit", 0)) if isinstance(lang_counts, dict) else 0
        instances.append({
            "task_id": tid,
            "repo": task_meta["repo"],
            "language": task_meta["language"],
            "solution_language": "MoonBit",
            "description": task_meta["description"],
            "score": score,
            "passed": passed,
            "total": total,
            "error_code": None,
            "cost": float(cost_map.get(tid, 0.0)),
            "calls": int(calls_map.get(tid, 0)),
            "turns": int(calls_map.get(tid, 0)),
            "input_tokens": 0,
            "output_tokens": int(tokens_map.get(tid, 0)),
            "cached_tokens": 0,
            "reasoning_tokens": 0,
            "duration": None,
            "exit_status": "",
            "tar_size": 0,
            "mbt_files": 0,
            "mbt_lines": mbt_lines,
            "has_tar": False,
        })

    model_display = meta_sys.get("model") or run_slug
    inferred_provider, inferred_logo, inferred_color = infer_provider_and_logo(meta_sys.get("provider") or model_display)
    provider = meta_sys.get("provider") or inferred_provider
    logo = meta_sys.get("logo") or inferred_logo
    agent_display = meta_sys.get("agent") or "Unknown"

    n = len(instances) or 1
    # Upstream: unattempted benchmark tasks contribute zero, not an inflated
    # attempted-only average. Optional usage stats remain per attempted task.
    n_total = len(benchmark_instances())
    scores = [x["score"] for x in instances] + [0.0] * (n_total - len(instances))
    mean_score = sum(scores) / n_total
    resolved = sum(1 for s in scores if s >= 1.0) / n_total
    almost_resolved = sum(1 for s in scores if s >= 0.95) / n_total
    total_cost = sum(x["cost"] for x in instances)
    total_calls = sum(x["calls"] for x in instances)
    total_out_tokens = sum(x["output_tokens"] for x in instances)
    total_mbt_lines = sum(x["mbt_lines"] for x in instances)

    release_date_str = meta_sys.get("release_date")
    try:
        dt = datetime.fromisoformat(str(release_date_str)).replace(tzinfo=timezone.utc) if release_date_str else datetime.fromtimestamp(sub_dir.stat().st_mtime, tz=timezone.utc)
    except ValueError:
        dt = datetime.fromtimestamp(sub_dir.stat().st_mtime, tz=timezone.utc)

    return {
        "slug": run_slug,
        "dir_name": sub_dir.name,
        "source_dir": str(sub_dir),
        "pointer": ptr,
        "remote_base_url": _parse_github_raw_base(ptr),
        "model": model_display,
        "raw_model": model_display,
        "provider": provider,
        "logo": logo,
        "color": inferred_color,
        "agent": agent_display,
        "language_constraint": meta_sys.get("language_constraint") or "MoonBit",
        "date_ms": int(dt.timestamp() * 1000),
        "date_str": dt.strftime("%b %d, %Y"),
        "score": mean_score,
        "resolved": resolved,
        "almost_resolved": almost_resolved,
        "cost": total_cost / n,
        "total_cost": total_cost,
        "calls": round(total_calls / n),
        "total_calls": total_calls,
        "tokens": round(total_out_tokens / n),
        "total_tokens": total_out_tokens,
        "total_mbt_lines": total_mbt_lines,
        "n_instances": len(instances),
        "system_prompt": "",
        "instance_prompt": "",
        "histogram": compute_histogram(scores),
        "cumulative": compute_cumulative(scores),
        "instances": sorted(instances, key=lambda x: -x["score"]),
    }


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Generate the ProgramBench MoonBit static site from registered submissions or local run directories.")
    parser.add_argument("--submissions-dir", default=str(repo_root / "submissions"), help="Directory containing submissions/<id>/ folders (used when --run is omitted)")
    parser.add_argument("--registry-repo", default="", help="Optional git URL of a submissions registry repo (e.g. https://github.com/SalmonAI99/moonBench-submissions.git) to clone and read submissions/ from")
    parser.add_argument("--run", action="append", default=[], help="Optional explicit run directory path (can be repeated)")
    parser.add_argument("--label", action="append", default=[], help="Optional display label for each --run (in order)")
    parser.add_argument("--out", default=str(repo_root / "dist"), help="Output directory for the generated static site")
    parser.add_argument("--assets", default=str(repo_root / "static"), help="Path to static assets directory")
    parser.add_argument("--ref-index", default="", help="Optional official trace_index.json for task descriptions/languages")
    parser.add_argument("--symlink-tarballs", action="store_true", help="Symlink submission.tar.gz instead of copying")
    parser.add_argument("--no-tarballs", action="store_true", help="Do not copy submission.tar.gz into dist/ (rely on artifacts.json or .url pointers)")
    args = parser.parse_args()

    out_dir = Path(args.out).resolve()
    assets_dir = Path(args.assets).resolve()
    ref_index = Path(args.ref_index) if args.ref_index else None

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    # Copy static CSS / JS / images
    shutil.copytree(assets_dir, out_dir / "static")

    catalog = load_reference_tasks(ref_index)
    data_runs_dir = out_dir / "data" / "runs"
    data_runs_dir.mkdir(parents=True, exist_ok=True)

    link_mode = "none" if args.no_tarballs else ("symlink" if args.symlink_tarballs else "copy")

    runs: list[dict[str, Any]] = []
    if args.run:
        for i, run_path_str in enumerate(args.run):
            run_path = Path(run_path_str).resolve()
            lbl = args.label[i] if i < len(args.label) else None
            sub_meta = load_submission_manifest(run_path)
            runs.append(ingest_run(
                run_path,
                slug=None,
                label=lbl,
                catalog=catalog,
                out_artifacts_dir=data_runs_dir,
                link_mode=link_mode,
                submission_meta=sub_meta,
            ))
    else:
        tmp_reg_ctx = None
        if args.registry_repo:
            import subprocess
            import tempfile
            tmp_reg_ctx = tempfile.TemporaryDirectory(prefix="moonbench-reg-")
            clone_dir = Path(tmp_reg_ctx.name) / "registry"
            subprocess.run(["git", "clone", "--depth", "1", args.registry_repo, str(clone_dir)], check=True)
            sub_root = (clone_dir / "submissions") if (clone_dir / "submissions").exists() else clone_dir
        else:
            sub_root = Path(args.submissions_dir).resolve()
        if not sub_root.is_dir():
            raise ValueError(f"Missing registry submissions directory: {sub_root}")
        from validate_submissions import check_entry
        if sub_root.exists():
            for sub_dir in sorted(p for p in sub_root.iterdir() if p.is_dir() and not p.name.startswith(".")):
                errors = check_entry(sub_dir)
                if errors:
                    raise ValueError(f"{sub_dir.name}: {'; '.join(errors)}")
                runs.append(ingest_registry_entry(
                    sub_dir,
                    catalog=catalog,
                    out_artifacts_dir=data_runs_dir,
                    link_mode=link_mode,
                ))
        if tmp_reg_ctx is not None:
            tmp_reg_ctx.cleanup()

    sorted_runs = sorted(runs, key=lambda r: -r["score"])
    primary_run = sorted_runs[0] if sorted_runs else None

    # Collect unique tasks across all runs (fallback to KNOWN_TASKS when there are 0 submissions)
    task_map: dict[str, dict[str, str]] = {}
    for r in runs:
        for inst in r["instances"]:
            if inst["task_id"] not in task_map:
                task_map[inst["task_id"]] = {
                    "id": inst["task_id"],
                    "repo": inst["repo"],
                    "language": inst["language"],
                    "description": inst["description"],
                }
    if not task_map:
        for tid, meta in KNOWN_TASKS.items():
            task_map[tid] = {"id": tid, **meta}
    all_tasks = sorted(task_map.values(), key=lambda t: t["id"])

    # Write trace/index.json (compatible with trace_view_local.js)
    trace_index = {
        "runs": [
            {
                "slug": r["slug"],
                "model": r["model"],
                "provider": r["provider"],
                "agent": r["agent"],
                "logo": r["logo"],
                "language_constraint": "MoonBit",
                **({"base_url": r["remote_base_url"]} if r.get("remote_base_url") and not (data_runs_dir / r["slug"]).exists() else {}),
                **({"source": r["pointer"].get("source"), "commit": r["pointer"].get("commit")} if r.get("pointer") else {}),
            }
            for r in sorted_runs
        ],
        "tasks": [{"id": t["id"], "repo": t["repo"], "language": t["language"]} for t in all_tasks],
        "scores": {
            r["slug"]: {inst["task_id"]: inst["score"] for inst in r["instances"]}
            for r in sorted_runs
        },
    }
    (out_dir / "trace").mkdir(parents=True, exist_ok=True)
    (out_dir / "trace" / "index.json").write_text(json.dumps(trace_index, indent=2), encoding="utf-8")
    (out_dir / "trace" / "index.html").write_text(build_trace_page(), encoding="utf-8")

    # Write main index.html
    (out_dir / "index.html").write_text(build_index_page(sorted_runs, all_tasks, primary_run), encoding="utf-8")

    # Write per-run pages
    for idx, r in enumerate(sorted_runs, 1):
        rdir = out_dir / "run" / r["slug"]
        rdir.mkdir(parents=True, exist_ok=True)
        (rdir / "index.html").write_text(build_run_page(r, idx), encoding="utf-8")

    # Write per-task pages
    for t in all_tasks:
        tdir = out_dir / "task" / t["id"]
        tdir.mkdir(parents=True, exist_ok=True)
        (tdir / "index.html").write_text(build_task_page(t, sorted_runs), encoding="utf-8")

    # Write tasks/, extended/, and submission-guide/
    (out_dir / "tasks").mkdir(parents=True, exist_ok=True)
    (out_dir / "tasks" / "index.html").write_text(build_heatmap_and_extended(sorted_runs, all_tasks, "tasks"), encoding="utf-8")
    (out_dir / "extended").mkdir(parents=True, exist_ok=True)
    (out_dir / "extended" / "index.html").write_text(build_heatmap_and_extended(sorted_runs, all_tasks, "extended"), encoding="utf-8")
    (out_dir / "submission-guide").mkdir(parents=True, exist_ok=True)
    (out_dir / "submission-guide" / "index.html").write_text(build_submission_guide_page(), encoding="utf-8")

    print(f"Built ProgramBench MoonBit site at {out_dir}")
    for r in sorted_runs:
        print(f"  - {r['model']} ({r['slug']}): {r['score']*100:.1f}% mean across {r['n_instances']} tasks | ${r['total_cost']:.2f} | {r['total_mbt_lines']:,} .mbt LOC")


if __name__ == "__main__":
    main()
