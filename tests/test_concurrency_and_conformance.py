"""Concurrency stress, upstream strict conformance, and private-leak scan tests."""

from __future__ import annotations

import multiprocessing
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from okf_grid.gate import UpsertRequest
from okf_grid.okf_adapters import read_bundle_adapter
from okf_grid.server import build_vault_runtime

REPO_ROOT = Path(__file__).resolve().parent.parent


def _concept_markdown(page_id: str, title: str, body: str, project: str) -> str:
    """Render a minimal hand-written OKF concept page (bypassing the write gate)."""

    return (
        "---\n"
        'type: "concept"\n'
        f'title: "{title}"\n'
        f'x-kb-id: "{page_id}"\n'
        f'x-kb-project: "{project}"\n'
        "---\n\n"
        f"{body}\n"
    )


def _writer_worker(vault_root: str, worker_id: int, queue: Any) -> None:
    """Create then patch ten private pages while reading the shared index."""

    errors: list[str] = []
    expected_paths: list[str] = []
    ops = 0
    try:
        runtime = build_vault_runtime(Path(vault_root))
        created: list[tuple[str, str]] = []
        for index in range(10):
            rel_path = f"w{worker_id}/pages/p{index:02d}.md"
            result = runtime.gate.upsert_page(
                UpsertRequest(
                    rel_path=rel_path,
                    card_type="concept",
                    title=f"Worker {worker_id} Page {index}",
                    project=f"w{worker_id}",
                    body=f"# Worker {worker_id} Page {index}\n\ninitial body {index}\n",
                )
            )
            ops += 1
            if not result.get("ok"):
                errors.append(f"create {rel_path}: {result}")
                continue
            expected_paths.append(rel_path)
            created.append((rel_path, str(result["sha256"])))

            runtime.searcher.search_wiki(f"Worker {worker_id} Page {index}")
            if not runtime.searcher.get_page(rel_path=rel_path).get("found"):
                errors.append(f"get_page missing immediately after upsert: {rel_path}")

        for rel_path, sha256 in created:
            result = runtime.gate.upsert_page(
                UpsertRequest(
                    rel_path=rel_path,
                    mode="patch",
                    expected_sha256=sha256,
                    card_type="concept",
                    title=f"Worker {worker_id} Patched",
                    project=f"w{worker_id}",
                    body=f"# Patched\n\npatched body for {rel_path}\n",
                )
            )
            ops += 1
            if not result.get("ok"):
                errors.append(f"patch {rel_path}: {result}")
    except BaseException as exc:  # noqa: BLE001 - surface every worker failure to the parent
        errors.append(f"{type(exc).__name__}: {exc}")
    finally:
        queue.put(
            {
                "worker_id": worker_id,
                "ops": ops,
                "errors": errors,
                "expected_paths": expected_paths,
            }
        )


def _sync_worker(vault_root: str, queue: Any) -> None:
    """Create/rename/delete external pages and force concurrent syncs + searches."""

    errors: list[str] = []
    expected_paths: list[str] = []
    ops = 0
    try:
        runtime = build_vault_runtime(Path(vault_root))
        ext_dir = Path(vault_root) / "wiki" / "ext-worker"
        ext_dir.mkdir(parents=True, exist_ok=True)

        names = [f"e{index:02d}" for index in range(8)]
        for name in names:
            path = ext_dir / f"{name}.md"
            path.write_text(
                _concept_markdown(
                    f"ext-worker-{name}", f"External {name}", f"external body {name}", "ext-worker"
                ),
                encoding="utf-8",
            )
            ops += 1

        runtime.sync.ensure_synced(force=True)
        ops += 1
        runtime.searcher.search_wiki("External")
        ops += 1

        for name in ("e00", "e01"):
            (ext_dir / f"{name}.md").rename(ext_dir / f"{name}-renamed.md")
            ops += 1

        for name in ("e06", "e07"):
            (ext_dir / f"{name}.md").unlink()
            ops += 1

        runtime.sync.ensure_synced(force=True)
        ops += 1

        for _ in range(5):
            runtime.searcher.search_wiki("external")
            ops += 1

        expected_paths = [
            "ext-worker/e02.md",
            "ext-worker/e03.md",
            "ext-worker/e04.md",
            "ext-worker/e05.md",
            "ext-worker/e00-renamed.md",
            "ext-worker/e01-renamed.md",
        ]
    except BaseException as exc:  # noqa: BLE001 - surface every worker failure to the parent
        errors.append(f"{type(exc).__name__}: {exc}")
    finally:
        queue.put(
            {
                "worker_id": 3,
                "ops": ops,
                "errors": errors,
                "expected_paths": expected_paths,
            }
        )


def test_demo_bundle_passes_builtin_lint_and_upstream_strict_rules(tmp_path: Path) -> None:
    demo_copy = tmp_path / "demo-bundle"
    shutil.copytree(REPO_ROOT / "examples" / "demo-bundle", demo_copy)

    config_path = demo_copy / ".okf-grid.yaml"
    config_text = config_path.read_text(encoding="utf-8")
    if not config_text.endswith("\n"):
        config_text += "\n"
    config_path.write_text(config_text + "embedding_enabled: false\n", encoding="utf-8")

    runtime = build_vault_runtime(demo_copy)
    result = runtime.linter.run(run_external=False, fix=False)

    assert result["counts"]["error"] == 0, result["errors"]
    assert result["counts"]["warning"] == 0, result["warnings"]
    assert all(item["code"] != "orphan_pages" for item in result["warnings"])

    env_validator = os.environ.get("OKF_UPSTREAM_VALIDATE_PY")
    candidate_validators = (
        [Path(env_validator)]
        if env_validator
        else [
            Path("/tmp/okf_validate.py"),
            Path.home() / ".cache" / "okf-grid" / "tools" / "okf_validate.py",
        ]
    )
    validator_path = next((p for p in candidate_validators if p.is_file()), None)
    if validator_path is None:
        pytest.skip("Upstream okf validate.py not found")

    proc = subprocess.run(
        [sys.executable, str(validator_path), "--strict", str(demo_copy / "wiki")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "The bundle is conformant." in proc.stdout


def test_four_process_mixed_read_write_delete_rename_zero_errors(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    (vault / "wiki").mkdir(parents=True, exist_ok=True)
    (vault / "raw").mkdir(parents=True, exist_ok=True)
    (vault / ".okf-grid.yaml").write_text(
        "embedding_enabled: false\nsync_ttl_sec: 0.05\n", encoding="utf-8"
    )
    (vault / "wiki" / "index.md").write_text(
        '---\nokf_version: "0.3"\n---\n\n# Index\n', encoding="utf-8"
    )
    (vault / "wiki" / "log.md").write_text("# Log\n", encoding="utf-8")
    (vault / "raw" / "manifest.json").write_text(
        '{"version": 1, "files": {}}', encoding="utf-8"
    )

    # Initialize the DB schema (and WAL mode) before workers race for it.
    runtime = build_vault_runtime(vault)

    ctx = multiprocessing.get_context("spawn")
    queue = ctx.Queue()
    processes = [
        ctx.Process(target=_writer_worker, args=(str(vault), worker_id, queue))
        for worker_id in range(3)
    ]
    processes.append(ctx.Process(target=_sync_worker, args=(str(vault), queue)))

    for process in processes:
        process.start()

    for process in processes:
        process.join(timeout=240)
    still_alive = [process for process in processes if process.is_alive()]
    for process in still_alive:
        process.terminate()
        process.join(timeout=30)
    assert still_alive == [], "a worker process did not exit in time"

    results = [queue.get(timeout=60) for _ in processes]
    assert all(process.exitcode == 0 for process in processes), [
        process.exitcode for process in processes
    ]

    by_worker = {result["worker_id"]: result for result in results}
    assert set(by_worker) == {0, 1, 2, 3}
    for worker_id in range(4):
        assert by_worker[worker_id]["errors"] == [], by_worker[worker_id]["errors"]
        assert by_worker[worker_id]["ops"] == 20, by_worker[worker_id]["ops"]
    assert sum(result["ops"] for result in results) >= 80

    # Final quiescent sync reconciles everything written by the four processes.
    runtime.sync.ensure_synced(force=True)

    expected_paths = sorted(
        {rel_path for result in results for rel_path in result["expected_paths"]}
    )
    wiki_root = vault / "wiki"
    adapter, _declared, _warning = read_bundle_adapter(wiki_root)

    conn = runtime.store.connect()
    try:
        sync_errors = conn.execute("SELECT * FROM sync_errors").fetchall()
        assert sync_errors == [], [dict(row) for row in sync_errors]

        db_paths = {
            str(row[0]) for row in conn.execute("SELECT rel_path FROM pages")
        }
        for rel_path in expected_paths:
            assert (wiki_root / rel_path).is_file(), f"missing on disk: {rel_path}"
            assert rel_path in db_paths, f"missing in SQLite pages: {rel_path}"

        on_disk = [
            path.relative_to(wiki_root).as_posix()
            for path in wiki_root.rglob("*.md")
            if path.is_file() and not adapter.is_reserved_or_hidden(
                path.relative_to(wiki_root).as_posix()
            )
        ]
        page_count = int(
            conn.execute("SELECT COUNT(*) FROM pages").fetchone()[0]
        )
        assert page_count == len(on_disk), (page_count, sorted(on_disk))
    finally:
        conn.close()


def test_no_private_leak_in_tracked_files() -> None:
    root = Path(__file__).resolve().parent.parent
    self_path = Path(__file__).resolve()

    def collect_files() -> list[Path]:
        collected: list[Path] = []
        for base in (root / "src", root / "examples", root / "tests"):
            if not base.is_dir():
                continue
            for path in base.rglob("*"):
                if not path.is_file():
                    continue
                if "__pycache__" in path.parts or path.suffix == ".pyc":
                    continue
                if path.resolve() == self_path:
                    continue
                collected.append(path)
        for name in ("README.md", "pyproject.toml", "LICENSE"):
            candidate = root / name
            if candidate.is_file() and candidate.resolve() != self_path:
                collected.append(candidate)
        return collected

    deny_patterns = [
        "/" + "Users/",
        "/" + "home/",
        "C:" + "\\Users\\",
        "~/" + "private-workspace/",
    ]
    for term in os.environ.get("OKF_GRID_PRIVATE_DENYLIST", "").split(","):
        stripped = term.strip()
        if stripped:
            deny_patterns.append(stripped)

    leaks: list[str] = []
    for path in collect_files():
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        relative = path.relative_to(root).as_posix()
        for lineno, line in enumerate(text.splitlines(), start=1):
            for pattern in deny_patterns:
                if pattern in line:
                    leaks.append(f"{relative}:{lineno}: matched deny pattern {pattern!r}")

    assert leaks == [], "\n".join(leaks)
