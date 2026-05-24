import os
import pathlib
import stat
import subprocess


REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_run_eval_rpm_does_not_require_stats_env(tmp_path):
    args_file = tmp_path / "python_args.txt"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake_python = bin_dir / "python"
    fake_python.write_text(
        "#!/usr/bin/env bash\n"
        "printf '%s\\n' \"$@\" > \"$ARGS_FILE\"\n",
        encoding="utf-8",
    )
    fake_python.chmod(fake_python.stat().st_mode | stat.S_IXUSR)

    env = os.environ.copy()
    env.pop("STATS", None)
    env["ARGS_FILE"] = str(args_file)
    env["PATH"] = f"{bin_dir}{os.pathsep}{env['PATH']}"

    result = subprocess.run(
        ["bash", str(REPO_ROOT / "open_loop/run_eval_rpm.sh")],
        cwd=REPO_ROOT,
        env=env,
        text=True,
        capture_output=True,
    )

    assert result.returncode == 0, result.stderr
    args = args_file.read_text(encoding="utf-8").splitlines()
    assert args[:2] == ["-B", "open_loop/eval_ercp_open_loop_rpm.py"]
    assert "--stats" not in args
