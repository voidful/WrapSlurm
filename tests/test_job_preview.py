"""Scheduler calls are replaced, even for the interactive preview path."""
import re
import shlex
import sys
from unittest.mock import Mock

import pytest

from wrapslurm import job_runner as runner


FLAGS = ["-p", "gpu", "-A", "demo", "-c", "4", "--mem", "16G", "-G", "2", "-t", "00:20:00"]


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    forbidden = Mock(side_effect=AssertionError("unexpected scheduler, prompt or config write"))
    for name in ("save_user_defaults", "prompt_missing_params", "get_default_account",
                 "query_partition_resources", "run_interactive", "submit_sbatch"):
        monkeypatch.setattr(runner, name, forbidden)
    monkeypatch.setattr(runner, "is_interactive_available", lambda: True)
    monkeypatch.setattr(runner, "load_user_defaults", lambda: {})
    monkeypatch.setattr(runner.subprocess, "run", forbidden)
    yield
    forbidden.assert_not_called()
    assert not list(tmp_path.iterdir())


def invoke(monkeypatch, args):
    monkeypatch.setattr(sys, "argv", ["wr", *args])
    runner.main()


@pytest.mark.parametrize("preview", ["--dry-run", "--offline"])
def test_preview_roundtrip(monkeypatch, capsys, preview):
    argv = ["python", "my train.py", "--data", "my corpus", "it's $3", ""]
    invoke(monkeypatch, [preview, *FLAGS, "--report-dir", "my logs", "--", *argv])
    output = capsys.readouterr().out
    assert '#SBATCH -o "my logs/%j.out"' in output
    assert "#SBATCH --gres=gpu:2" in output
    command = output.strip().splitlines()[-1]
    assert shlex.split(shlex.split(command)[-1]) == argv


@pytest.mark.parametrize("extra", [[], ["bash"], ["--interactive"]])
def test_never_allocate(monkeypatch, capsys, extra):
    invoke(monkeypatch, ["--dry-run", *FLAGS, *extra])
    assert "srun " in capsys.readouterr().out


@pytest.mark.parametrize("args", [
    ["--offline", "python", "train.py"],
    ["--dry-run", "--save-defaults", *FLAGS],
    ["--dry-run", *FLAGS, "-N", "0", "python"],
    ["--offline", *FLAGS, "-J", "bad\nname", "python"],
    [*FLAGS, "python", "train.py", "--dry-run"],
])
def test_errors(monkeypatch, args):
    with pytest.raises(SystemExit) as stop:
        invoke(monkeypatch, args)
    assert stop.value.code == 2


def test_cpu_only(monkeypatch, capsys):
    invoke(monkeypatch, ["--offline", *FLAGS, "-G", "0", "python", "train.py"])
    assert "--gres" not in capsys.readouterr().out


@pytest.mark.parametrize("nodes,gpus", [(2, 2), (3, 0), (4, 3)])
def test_requested_gpu_totals(monkeypatch, capsys, nodes, gpus):
    invoke(monkeypatch, ["--offline", *FLAGS, "-N", str(nodes), "-G", str(gpus), "python", "train.py"])
    output = capsys.readouterr().out
    assert re.search(rf"GPUs per node\D+{gpus}\b", output)
    assert re.search(rf"Total GPUs\D+{nodes * gpus}\b", output)
    if gpus:
        assert f"#SBATCH --gres=gpu:{gpus}" in output
    else:
        assert "--gres" not in output


@pytest.mark.parametrize("mode", ["--offline", "--dry-run", "--save-defaults"])
@pytest.mark.parametrize("flag,value,option", [
    ("-G", "-1", "--gpus"),
    ("-N", "0", "--nodes"),
    ("-c", "0", "--cpus-per-task"),
    ("-n", "-3", "--tasks-per-node"),
])
def test_count_errors_precede_defaults_and_queries(monkeypatch, capsys, mode, flag, value, option):
    monkeypatch.setenv("COLUMNS", "42")
    monkeypatch.setattr(runner, "load_user_defaults", Mock(side_effect=AssertionError("read defaults")))
    with pytest.raises(SystemExit) as stop:
        invoke(monkeypatch, [mode, flag, value])
    assert stop.value.code == 2
    captured = capsys.readouterr()
    assert not captured.out
    first = captured.err.splitlines()[0]
    assert option in first and value in first
    assert "--help" in captured.err


def test_child_count_flags_are_not_wrapper_options(monkeypatch, capsys):
    invoke(monkeypatch, ["--offline", *FLAGS, "--", "train", "--nodes", "0", "-G", "-1"])
    assert "train --nodes 0 -G -1" in capsys.readouterr().out


def test_save_zero_gpus_is_allowed(monkeypatch):
    save = Mock()
    monkeypatch.setattr(runner, "save_user_defaults", save)
    invoke(monkeypatch, ["--save-defaults", "--gpus", "0"])
    save.assert_called_once_with({"gpus": 0})
