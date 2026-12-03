"""Check the low-RAM runtime preparation on CPU: a fresh isolated build, an idempotent
rerun, and a destination that is never replaced or half-written.

Each case builds into a temporary destination through the real `bin/prepare-runtime`, so the
pinned wheel, both recorded patches and the four qualified hashes are exercised end to end.
Nothing here touches `.local/qualified-runtime`, the installed wheel or the model.
"""
import contextlib
import importlib.machinery
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import tempfile
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]


def load_prepare():
    path = ROOT / "bin/prepare-runtime"
    loader = importlib.machinery.SourceFileLoader("prepare_runtime", str(path))
    spec = importlib.util.spec_from_file_location("prepare_runtime", path, loader=loader)
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


def run(module, dest):
    """Run the script's entry point and keep its output out of this test's own report."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = module.main(["--dest", str(dest)])
    return code, out.getvalue(), err.getvalue()


def staging_dirs(parent):
    return {p.name for p in parent.glob("runtime.*") if p.is_dir()}


def repo_state():
    link = ROOT / ".local/qualified-runtime"
    return (str(link.resolve()) if os.path.lexists(link) else None,
            staging_dirs(ROOT / ".local"))


def check_fresh_build(module, tmp):
    hashes = module.expected_hashes()
    dest = tmp / "nested/q/qualified-runtime"
    code, out, _ = run(module, dest)
    assert code == 0, out
    assert dest.is_symlink()
    target = os.readlink(dest)
    assert not os.path.isabs(target), target
    assert module.is_qualified(dest, hashes)
    assert f"{len(hashes)} profile files match results/r3-live-profile.json" in out
    assert module.pinned_source()[1] in out

    built = dest.resolve()
    assert staging_dirs(dest.parent) == {built.name}
    assert built.parent == dest.parent.resolve()
    # Every module compiled, so the profile is not just byte-identical, it loads.
    assert list((built / "runtime_mlx/inkling/__pycache__").glob("model.cpython-*.pyc"))
    # Both recorded patches are in the tree, not just the four hashes they produce.
    model = (built / "runtime_mlx/inkling/model.py").read_text()
    assert "submit = mx.eval if T >= 16 else mx.async_eval" in model
    assert "loop_w_cache[i] = (wq_c, wo_c)" not in model
    assert "L.qkv_stage.dequant_f16(), L.o_stage.dequant_f16()" in model
    assert "del pending" in (built / "runtime_mlx/inkling/generate.py").read_text()
    modules = len(list((built / "runtime_mlx").rglob("*.py")))
    print(f"PASS fresh build published {len(hashes)} qualified files and compiled {modules} modules")


def check_rerun_is_idempotent(module, tmp):
    dest = tmp / "q/qualified-runtime"
    assert run(module, dest)[0] == 0
    built = dest.resolve()
    before = {p: p.stat().st_mtime_ns for p in built.rglob("*.py")}
    code, out, _ = run(module, dest)
    assert code == 0, out
    assert "already qualified" in out and "built" not in out
    assert dest.resolve() == built
    assert staging_dirs(dest.parent) == {built.name}
    assert {p: p.stat().st_mtime_ns for p in built.rglob("*.py")} == before
    print("PASS rerun keeps the existing qualified runtime untouched")


def check_real_directory(module, tmp):
    dest = tmp / "qualified"
    assert run(module, dest)[0] == 0
    built = dest.resolve()
    dest.unlink()
    built.rename(dest)
    assert run(module, dest)[0] == 0
    (dest / "runtime_mlx/runtime.py").unlink()
    assert run(module, dest)[0] == 1
    assert not (dest / "runtime_mlx/runtime.py").exists()


def check_mismatch_is_preserved(module, tmp):
    parent = tmp / "q"
    dest = parent / "qualified-runtime"
    (dest / "runtime_mlx/inkling").mkdir(parents=True)
    tampered = dest / "runtime_mlx/inkling/model.py"
    tampered.write_text("# locally edited runtime\n")
    code, _, err = run(module, dest)
    assert code == 1, code
    assert "different runtime" in err
    assert tampered.read_text() == "# locally edited runtime\n"
    assert not dest.is_symlink()
    assert staging_dirs(parent) == set()

    # The same rule applies to a link that points at someone else's copy.
    rival = tmp / "rival/qualified-runtime"
    (rival / "runtime_mlx/inkling").mkdir(parents=True)
    (rival / "runtime_mlx/inkling/model.py").write_text("# rival runtime\n")
    linked = tmp / "links/qualified-runtime"
    linked.parent.mkdir(parents=True)
    linked.symlink_to(os.path.relpath(rival, linked.parent))
    before = os.readlink(linked)
    code, _, err = run(module, linked)
    assert code == 1, code
    assert os.readlink(linked) == before and linked.resolve() == rival.resolve()
    assert staging_dirs(linked.parent) == set()
    print("PASS a mismatching directory and a foreign link are both left alone")


def check_wrong_pin_stops_before_building(module, tmp):
    real = module.resolve_install()
    broken = dict(real)
    broken["direct_url"] = json.dumps({"url": "https://github.com/ShinMegamiBoson/lookatmyquant.git",
                                       "vcs_info": {"vcs": "git", "commit_id": "0" * 40,
                                                    "requested_revision": "0" * 40}})
    dest = tmp / "q/qualified-runtime"
    with patch.object(module, "resolve_install", lambda: broken):
        code, _, err = run(module, dest)
    assert code == 1, code
    assert module.pinned_source()[1] in err and "0" * 40 in err
    assert not os.path.lexists(dest)
    assert staging_dirs(dest.parent) == set() and not dest.parent.exists()
    print("PASS an unpinned wheel is rejected before anything is written")


def check_output_hash_gate(module, tmp):
    hashes = dict(module.expected_hashes())
    hashes["inkling/model.py"] = "0" * 64
    dest = tmp / "q/qualified-runtime"
    with patch.object(module, "expected_hashes", lambda: hashes):
        code, _, err = run(module, dest)
    assert code == 1, code
    assert "expects" in err and "0" * 64 in err
    assert not os.path.lexists(dest)
    assert staging_dirs(dest.parent) == set()
    print("PASS a tree that misses the qualified hashes leaves no partial output")


def check_concurrent_publish(module, tmp):
    dest = tmp / "q/qualified-runtime"
    real_build = module.build

    def racing_build(source, staging, hashes):
        real_build(source, staging, hashes)
        # Another run finishes and publishes an identical tree first.
        rival = Path(tempfile.mkdtemp(prefix="runtime.", dir=dest.parent))
        shutil.copytree(staging, rival, dirs_exist_ok=True)
        dest.symlink_to(os.path.relpath(rival, dest.parent))

    with patch.object(module, "build", racing_build):
        code, out, _ = run(module, dest)
    assert code == 0, out
    assert module.is_qualified(dest, module.expected_hashes())
    assert staging_dirs(dest.parent) == {dest.resolve().name}
    print("PASS a concurrent publish is adopted and this run's staging copy is removed")


def check_resolution_ignores_the_shell(module, tmp):
    # A hostile PYTHONPATH and a decoy package in the working directory must not be used.
    trap = tmp / "trap"
    for base in (trap / "path", trap / "cwd"):
        (base / "runtime_mlx/inkling").mkdir(parents=True)
        (base / "runtime_mlx/__init__.py").write_text("raise SystemExit('decoy')\n")
        (base / "runtime_mlx/inkling/model.py").write_text("# decoy\n")
    dest = tmp / "q/qualified-runtime"
    cwd = os.getcwd()
    try:
        os.chdir(trap / "cwd")
        with patch.dict(os.environ, {"PYTHONPATH": str(trap / "path")}):
            code, out, err = run(module, dest)
    finally:
        os.chdir(cwd)
    assert code == 0, (out, err)
    assert module.is_qualified(dest, module.expected_hashes())
    print("PASS resolution uses the repository environment, not PYTHONPATH or the cwd")


def test_prepare_runtime():
    module = load_prepare()
    real_link, real_staging = repo_state()
    if real_link is not None:
        assert module.is_qualified(ROOT / ".local/qualified-runtime", module.expected_hashes()), \
            "the checkout's qualified runtime no longer matches results/r3-live-profile.json"
        print(f"PASS the checkout's runtime is qualified: {real_link}")
    for check in (check_fresh_build, check_rerun_is_idempotent, check_real_directory, check_mismatch_is_preserved,
                  check_wrong_pin_stops_before_building, check_output_hash_gate,
                  check_concurrent_publish, check_resolution_ignores_the_shell):
        with tempfile.TemporaryDirectory() as scratch:
            check(module, Path(scratch))
    assert repo_state() == (real_link, real_staging), "the test changed .local/qualified-runtime"
    print("PASS .local/qualified-runtime and the installed wheel are unchanged")


if __name__ == "__main__":
    test_prepare_runtime()
