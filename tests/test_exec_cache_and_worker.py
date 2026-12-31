"""Unit and integration tests for persistent executable disk caching and resident worker/batch CLI."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
from typing import Tuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from benchmarks.benchmark_synthetic_e2e import generate_dataset
from pallax.cli import main as cli_main
from pallax.config import PipelineConfig
from pallax.io.colmap import read_reconstruction
from pallax.kernels.compilation import pallax_jit
from pallax.kernels.cute.runtime import ensure_cute_ffi_registered, get_cute_elf_cache_stats
from pallax.kernels.exec_cache import (
    get_exec_cache_dir,
    get_exec_cache_stats,
    is_exec_cache_enabled,
    reset_exec_cache_stats,
    reset_source_fingerprint,
)
from pallax.worker import (
    PallaxServer,
    PallaxWorker,
    discover_batch_scenes,
    load_batch_manifest,
    reconstruct_batch,
    send_worker_request,
)

# ---------------------------------------------------------------------------
# Module-level functions used to test @pallax_jit(..., disk_cache="force")
# ---------------------------------------------------------------------------
_TRACE_COUNTS = {"basic": 0, "static_bool": 0, "donate": 0, "prng": 0}


@pallax_jit(disk_cache="force", static_argnames=("scale",))
def _cached_affine(x: jnp.ndarray, b: jnp.ndarray, scale: float = 2.0) -> jnp.ndarray:
    _TRACE_COUNTS["basic"] += 1
    return x * jnp.asarray(scale, dtype=x.dtype) + b


@pallax_jit(disk_cache="force", static_argnames=("mode",))
def _cached_bool_int_sep(x: jnp.ndarray, mode: object) -> jnp.ndarray:
    _TRACE_COUNTS["static_bool"] += 1
    if mode is True:
        return x + 10.0
    if mode == 1:
        return x + 100.0
    return x


@pallax_jit(disk_cache="force", donate_argnums=(0,))
def _cached_donate(buf: jnp.ndarray, delta: jnp.ndarray) -> jnp.ndarray:
    _TRACE_COUNTS["donate"] += 1
    return buf + delta


@pallax_jit(disk_cache="force")
def _cached_prng_step(key: jnp.ndarray, x: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
    _TRACE_COUNTS["prng"] += 1
    k1, k2 = jax.random.split(key)
    return k1, x + jax.random.uniform(k2, x.shape, dtype=x.dtype)


def _small_fast_config() -> PipelineConfig:
    cfg = PipelineConfig()
    return cfg.replace(
        run_dense=False,
        sift=cfg.sift.replace(max_num_features=768, max_image_size=320),
        sfm=cfg.sfm.replace(shared_camera=True),
    )


# ---------------------------------------------------------------------------
# 1. Persistent Executable Disk Cache Tests
# ---------------------------------------------------------------------------


def test_exec_cache_disk_hit_skips_retrace_and_handles_static_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cache_dir = tmp_path / "exec_cache"
    monkeypatch.setenv("PALLAX_EXEC_CACHE", "1")
    monkeypatch.setenv("PALLAX_EXEC_CACHE_DIR", str(cache_dir))
    assert is_exec_cache_enabled() is True
    assert get_exec_cache_dir() == cache_dir

    _TRACE_COUNTS["basic"] = 0
    _cached_affine.clear_cache()
    reset_exec_cache_stats()

    x = jnp.arange(8, dtype=jnp.float32)
    b = jnp.ones(8, dtype=jnp.float32)

    # 1) Cold miss -> traces once and writes executable to disk
    y1 = _cached_affine(x, b)
    np.testing.assert_allclose(np.asarray(y1), np.asarray(x) * 2.0 + 1.0, rtol=1e-6)
    assert _TRACE_COUNTS["basic"] == 1
    st = get_exec_cache_stats()
    assert st["disk_misses"] == 1
    assert st["disk_writes"] == 1
    assert list(cache_dir.rglob("*.plxexec"))

    # 2) Same signature via explicit default kwarg hits in-memory cache without re-tracing
    y2 = _cached_affine(x, b, scale=2.0)
    np.testing.assert_allclose(np.asarray(y2), np.asarray(y1), rtol=1e-6)
    assert _TRACE_COUNTS["basic"] == 1
    assert get_exec_cache_stats()["mem_hits"] == 1

    # 3) Clear in-memory cache (simulates fresh Python process!) -> must hit DISK with ZERO Python re-trace
    _cached_affine.clear_cache()
    y3 = _cached_affine(x * 3.0, b * 5.0)
    np.testing.assert_allclose(np.asarray(y3), (np.asarray(x) * 3.0) * 2.0 + 5.0, rtol=1e-6)
    assert _TRACE_COUNTS["basic"] == 1, "Disk cache hit should completely bypass Python tracing!"
    assert get_exec_cache_stats()["disk_hits"] == 1


def test_exec_cache_separates_bool_vs_int_static_args_and_handles_donate_prng(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("PALLAX_EXEC_CACHE", "1")
    monkeypatch.setenv("PALLAX_EXEC_CACHE_DIR", str(tmp_path / "exec_cache"))

    # bool True vs int 1 must NEVER collide
    _TRACE_COUNTS["static_bool"] = 0
    _cached_bool_int_sep.clear_cache()
    x = jnp.zeros(4, dtype=jnp.float32)
    out_true = _cached_bool_int_sep(x, True)
    out_one = _cached_bool_int_sep(x, 1)
    np.testing.assert_allclose(np.asarray(out_true), 10.0)
    np.testing.assert_allclose(np.asarray(out_one), 100.0)
    assert _TRACE_COUNTS["static_bool"] == 2

    _cached_bool_int_sep.clear_cache()
    np.testing.assert_allclose(np.asarray(_cached_bool_int_sep(x, True)), 10.0)
    np.testing.assert_allclose(np.asarray(_cached_bool_int_sep(x, 1)), 100.0)
    assert _TRACE_COUNTS["static_bool"] == 2

    # donate_argnums=(0,) works across disk reload
    _TRACE_COUNTS["donate"] = 0
    _cached_donate.clear_cache()
    r1 = _cached_donate(jnp.ones(6, dtype=jnp.float32), jnp.full(6, 2.0, dtype=jnp.float32))
    np.testing.assert_allclose(np.asarray(r1), 3.0)
    _cached_donate.clear_cache()
    r2 = _cached_donate(jnp.full(6, 4.0, dtype=jnp.float32), jnp.full(6, 5.0, dtype=jnp.float32))
    np.testing.assert_allclose(np.asarray(r2), 9.0)
    assert _TRACE_COUNTS["donate"] == 1

    # Typed PRNG keys work across disk reload
    _TRACE_COUNTS["prng"] = 0
    _cached_prng_step.clear_cache()
    k0 = jax.random.key(123)
    k1, p1 = _cached_prng_step(k0, x)
    _cached_prng_step.clear_cache()
    k1_disk, p1_disk = _cached_prng_step(k0, x)
    np.testing.assert_allclose(np.asarray(p1_disk), np.asarray(p1), rtol=0.0, atol=0.0)
    assert jnp.array_equal(jax.random.key_data(k1), jax.random.key_data(k1_disk))
    assert _TRACE_COUNTS["prng"] == 1


def test_exec_cache_corrupt_file_recovery_opt_out_and_transform_safety(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cache_dir = tmp_path / "exec_cache"
    monkeypatch.setenv("PALLAX_EXEC_CACHE", "1")
    monkeypatch.setenv("PALLAX_EXEC_CACHE_DIR", str(cache_dir))

    _TRACE_COUNTS["basic"] = 0
    _cached_affine.clear_cache()
    reset_exec_cache_stats()

    x = jnp.ones(4, dtype=jnp.float32)
    b = jnp.zeros(4, dtype=jnp.float32)
    _ = _cached_affine(x, b, scale=3.0)
    files = list(cache_dir.rglob("*.plxexec"))
    assert len(files) == 1

    # Corrupt cache file on disk -> must safely recover, recompile, and rewrite valid entry
    files[0].write_bytes(b"CORRUPTED_BYTES_1234567890")
    _cached_affine.clear_cache()
    y = _cached_affine(x, b, scale=3.0)
    np.testing.assert_allclose(np.asarray(y), 3.0)
    st = get_exec_cache_stats()
    assert st["disk_errors"] >= 1
    assert st["disk_writes"] >= 2

    # Nested jit / vmap / grad / disable_jit must bypass disk cache cleanly
    ys = jax.vmap(lambda v: _cached_affine(v, b, scale=3.0))(jnp.ones((3, 4), dtype=jnp.float32))
    assert ys.shape == (3, 4)
    g = jax.grad(lambda v: jnp.sum(_cached_affine(v, b, scale=3.0)))(x)
    np.testing.assert_allclose(np.asarray(g), 3.0)
    with jax.disable_jit():
        assert is_exec_cache_enabled() is False
        y_nojit = _cached_affine(x, b, scale=3.0)
        np.testing.assert_allclose(np.asarray(y_nojit), 3.0)

    # Opt-out PALLAX_EXEC_CACHE=0 disables disk cache cleanly
    monkeypatch.setenv("PALLAX_EXEC_CACHE", "0")
    assert is_exec_cache_enabled() is False
    reset_source_fingerprint()

    # CuTe ELF cache telemetry & FFI helper are always safe to call on CPU & GPU
    cute_st = get_cute_elf_cache_stats()
    assert {"disk_hits", "disk_misses", "disk_writes", "disk_errors"}.issubset(cute_st)
    assert isinstance(ensure_cute_ffi_registered(), bool)


# ---------------------------------------------------------------------------
# 2. Lazy Import & Zero-JAX Client Startup Guarantees
# ---------------------------------------------------------------------------


def test_pipeline_lazy_import_skips_flax_and_worker_module_skips_jax():
    repo_root = Path(__file__).resolve().parent.parent
    env = dict(os.environ)
    env["JAX_PLATFORMS"] = "cpu"

    # Importing pallax.pipeline must NOT eagerly pull in flax / pallax.nn
    out_pipe = subprocess.check_output(
        [
            sys.executable,
            "-c",
            (
                "import sys, pallax.pipeline; "
                "print(int('flax' in sys.modules), int('pallax.nn' in sys.modules))"
            ),
        ],
        cwd=repo_root,
        env=env,
        text=True,
    ).strip()
    assert out_pipe == "0 0", f"pallax.pipeline eagerly imported neural stack: {out_pipe}"

    # Importing pallax.worker + pallax.cli must NOT import jax, numpy, or flax
    out_worker = subprocess.check_output(
        [
            sys.executable,
            "-c",
            (
                "import sys, pallax.cli, pallax.worker; "
                "print(int('jax' in sys.modules), int('numpy' in sys.modules), int('flax' in sys.modules))"
            ),
        ],
        cwd=repo_root,
        env=env,
        text=True,
    ).strip()
    assert out_worker == "0 0 0", f"pallax.cli/pallax.worker eagerly imported heavy stack: {out_worker}"


# ---------------------------------------------------------------------------
# 3. Resident PallaxWorker, Batch API, PallaxServer (Unix Socket & Stdio) & CLI
# ---------------------------------------------------------------------------


def test_worker_batch_api_and_cli_manifest(tmp_path: Path):
    scenes_root = tmp_path / "scenes"
    s1 = scenes_root / "scene_a"
    s2 = scenes_root / "scene_b"
    generate_dataset(s1, num_views=4, W=320, H=240)
    generate_dataset(s2, num_views=4, W=320, H=240)

    discovered = discover_batch_scenes(scenes_root, tmp_path / "out_auto")
    assert [d["name"] for d in discovered] == ["scene_a", "scene_b"]

    cfg = _small_fast_config()
    results = reconstruct_batch(
        [
            {"name": "scene_a", "images": str(s1), "workspace": str(tmp_path / "ws_a")},
            {"name": "scene_b", "images": str(s2), "workspace": str(tmp_path / "ws_b")},
        ],
        config=cfg,
        mesher="none",
    )
    assert len(results) == 2
    assert all(r.ok and r.num_images >= 3 and r.num_points3d >= 20 for r in results)

    # Test continue_on_error with one bad scene and one valid scene
    worker = PallaxWorker(config=cfg, mesher="none")
    err_res = worker.run_batch(
        [
            {"name": "missing_scene", "images": str(tmp_path / "does_not_exist"), "workspace": str(tmp_path / "ws_bad")},
            {"name": "good_scene", "images": str(s1), "workspace": str(tmp_path / "ws_good")},
        ],
        continue_on_error=True,
    )
    assert err_res[0].ok is False and err_res[0].error
    assert err_res[1].ok is True and err_res[1].num_images >= 3
    w_stats = worker.stats()
    assert w_stats["jobs_completed"] == 1
    assert w_stats["jobs_failed"] == 1

    # Test `pallax batch --manifest ... --report ...` CLI roundtrip
    manifest_path = tmp_path / "manifest.json"
    report_path = tmp_path / "batch_report.json"
    manifest_path.write_text(
        json.dumps(
            {
                "jobs": [
                    {"name": "cli_a", "images": str(s1), "workspace": str(tmp_path / "ws_cli_a")},
                    {"name": "cli_b", "images": str(s2), "workspace": str(tmp_path / "ws_cli_b")},
                ]
            }
        ),
        encoding="utf-8",
    )
    assert len(load_batch_manifest(manifest_path)) == 2
    rc = cli_main(
        [
            "batch",
            "--manifest",
            str(manifest_path),
            "--no-dense",
            "--mesher",
            "none",
            "--quiet",
            "--report",
            str(report_path),
            "--sfm.shared_camera",
            "true",
            "--sift.max_num_features",
            "768",
            "--sift.max_image_size",
            "320",
        ]
    )
    assert rc == 0
    rep = json.loads(report_path.read_text(encoding="utf-8"))
    assert rep["ok"] is True and rep["succeeded"] == 2
    rec_a = read_reconstruction(tmp_path / "ws_cli_a" / "sparse" / "0", binary=True)
    assert len(rec_a.images) >= 3


def test_pallax_server_unix_socket_zero_jax_thin_client_and_stdio(tmp_path: Path, capsys):
    img_dir = tmp_path / "imgs"
    generate_dataset(img_dir, num_views=4, W=320, H=240)

    cfg = _small_fast_config()
    worker = PallaxWorker(config=cfg, mesher="none")
    sock_path = tmp_path / "pallax.sock"
    server = PallaxServer(worker, socket_path=sock_path, quiet=True)
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()
    assert server.ready_event.wait(timeout=15.0), "PallaxServer did not become ready"

    try:
        # 1) Ping via CLI control flag
        assert cli_main(["serve", "--socket", str(sock_path), "--ping"]) == 0
        ping_resp = json.loads(capsys.readouterr().out)
        assert ping_resp["ok"] is True and ping_resp["op"] == "ping"

        # 2) Run `pallax reconstruct --worker SOCK` in a FRESH subprocess and verify ZERO JAX import!
        ws_worker = tmp_path / "ws_worker"
        repo_root = Path(__file__).resolve().parent.parent
        env = dict(os.environ)
        env["JAX_PLATFORMS"] = "cpu"
        client_code = (
            "import sys; "
            "from pallax.cli import main; "
            f"rc = main(['reconstruct', '--worker', {str(sock_path)!r}, "
            f"'--images', {str(img_dir)!r}, '--workspace', {str(ws_worker)!r}, "
            "'--no-dense', '--mesher', 'none', '--quiet', "
            "'--sfm.shared_camera', 'true', '--sift.max_num_features', '768', '--sift.max_image_size', '320']); "
            "assert rc == 0; "
            "assert 'jax' not in sys.modules, 'Thin --worker client must NOT import jax!'; "
            "assert 'numpy' not in sys.modules, 'Thin --worker client must NOT import numpy!'; "
            "print('THIN_CLIENT_OK')"
        )
        out = subprocess.check_output(
            [sys.executable, "-c", client_code],
            cwd=repo_root,
            env=env,
            text=True,
        )
        assert "THIN_CLIENT_OK" in out
        rec = read_reconstruction(ws_worker / "sparse" / "0", binary=True)
        assert len(rec.images) >= 3 and len(rec.points3D) >= 20

        # 3) Unknown op returns clean error without crashing server
        bad = send_worker_request(sock_path, {"op": "does_not_exist"})
        assert bad["ok"] is False and "Unknown" in bad["error"]

        # 4) Graceful shutdown via CLI unlinks socket
        assert cli_main(["serve", "--socket", str(sock_path), "--shutdown"]) == 0
        shut = json.loads(capsys.readouterr().out)
        assert shut["ok"] is True and shut["op"] == "shutdown"
    finally:
        server.stop()
        srv_thread.join(timeout=10.0)
    assert not sock_path.exists()

    # 5) Test --stdio JSONL server mode
    ws_stdio = tmp_path / "ws_stdio"
    stdio_in = io.StringIO(
        "\n".join(
            [
                json.dumps({"op": "ping"}),
                json.dumps(
                    {
                        "op": "reconstruct",
                        "images": str(img_dir),
                        "workspace": str(ws_stdio),
                        "config": cfg.to_dict(),
                        "mesher": "none",
                    }
                ),
                json.dumps({"op": "shutdown"}),
            ]
        )
        + "\n"
    )
    stdio_out = io.StringIO()
    stdio_srv = PallaxServer(worker, quiet=True)
    assert stdio_srv.serve_stdio(stdin=stdio_in, stdout=stdio_out) == 0
    replies = [json.loads(line) for line in stdio_out.getvalue().strip().splitlines()]
    assert len(replies) == 3
    assert replies[0]["ok"] is True and replies[0]["op"] == "ping"
    assert replies[1]["ok"] is True and replies[1]["num_images"] >= 3
    assert replies[2]["ok"] is True and replies[2]["op"] == "shutdown"

    # 6) Verify `pallax info` reports exec_cache telemetry
    assert cli_main(["info"]) == 0
    info = json.loads(capsys.readouterr().out)
    assert "exec_cache_enabled" in info
    assert "exec_cache_dir" in info
    assert "exec_cache_stats" in info
    assert "cute_elf_cache_stats" in info
