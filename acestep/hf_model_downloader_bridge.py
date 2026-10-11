"""Run the installer's ``HF_model_downloader.py`` for automatic model downloads.

The Windows, RunPod and Massed Compute installers keep ``HF_model_downloader.py``
next to the ``ACE-Step_Premium`` folder and download the premium models with it
(parallel connections, resume and SHA256 verification). Models that are missing
when they are needed are fetched with that same script, exactly as
``Windows_Download_All_Models.bat --model <name>`` would fetch them.
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, Optional, Sequence, Tuple

from loguru import logger


HF_MODEL_DOWNLOADER_FILENAME = "HF_model_downloader.py"

_REPO_ROOT = Path(__file__).resolve().parents[1]
_READ_CHUNK_BYTES = 64 * 1024
_OUTPUT_TAIL_BYTES = 8 * 1024
_FAILURE_DETAIL_LINES = 4
# Concurrent runs would write the same ``.part`` files, so downloads are serialized.
_DOWNLOAD_LOCK = threading.Lock()


def find_hf_model_downloader() -> Optional[Path]:
    """Return the installer downloader script, or ``None`` when it is not installed.

    The installers place the script in the folder that contains the app folder,
    so the parent of the project root is checked before the project root itself.
    """

    roots = [os.environ.get("ACESTEP_PROJECT_ROOT", "").strip(), str(_REPO_ROOT)]
    for raw_root in roots:
        if not raw_root:
            continue
        root = Path(raw_root).expanduser().resolve()
        for candidate in (
            root.parent / HF_MODEL_DOWNLOADER_FILENAME,
            root / HF_MODEL_DOWNLOADER_FILENAME,
        ):
            if candidate.is_file():
                return candidate
    return None


def run_hf_model_downloader(
    model_keys: Sequence[str],
    checkpoints_dir: str | Path,
) -> Optional[Tuple[bool, str]]:
    """Download ``model_keys`` into ``checkpoints_dir`` with the installer downloader.

    Runs ``HF_model_downloader.py --model <keys> --dir <checkpoints_dir>`` with the
    current interpreter and mirrors its progress output to this process's console.
    Files that are already complete and verified are skipped by the downloader.

    Args:
        model_keys: Downloader targets, such as ``ACEStep_1_5_XL_SFT_BF16``.
        checkpoints_dir: Model directory that receives the files.

    Returns:
        ``None`` when the downloader script is not installed, otherwise
        ``(success, message)``.
    """

    script = find_hf_model_downloader()
    if script is None:
        return None

    keys = list(dict.fromkeys(str(key) for key in model_keys if str(key)))
    target_dir = Path(checkpoints_dir).expanduser().resolve()
    command = [sys.executable, str(script), "--model", *keys, "--dir", str(target_dir)]
    with _DOWNLOAD_LOCK:
        logger.info(
            "[Model Download] Downloading {} into {} with {}",
            ", ".join(keys),
            target_dir,
            script,
        )
        try:
            exit_code, output_lines = _run_and_mirror_output(command, cwd=script.parent)
        except OSError as exc:
            return False, f"Could not start {script.name}: {exc}"

    if exit_code == 0:
        return True, f"{', '.join(keys)} ready in {target_dir} ({script.name})"
    detail = "\n".join(output_lines[-_FAILURE_DETAIL_LINES:])
    message = f"{script.name} could not download {', '.join(keys)} (exit code {exit_code})."
    return False, (f"{message}\n{detail}" if detail else message)


def _run_and_mirror_output(command: list[str], *, cwd: Path) -> Tuple[int, list[str]]:
    """Run the downloader without a console window and mirror its output here."""

    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    env.setdefault("PYTHONIOENCODING", "utf-8")
    process = subprocess.Popen(
        command,
        cwd=str(cwd),
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    _track_for_cancel(process)
    tail = bytearray()
    try:
        while process.stdout is not None:
            chunk = process.stdout.read1(_READ_CHUNK_BYTES)
            if not chunk:
                break
            _write_to_console(chunk)
            tail += chunk
            del tail[:-_OUTPUT_TAIL_BYTES]
        exit_code = process.wait()
    except BaseException:
        process.kill()
        raise
    finally:
        _untrack_for_cancel(process)
    return exit_code, _output_lines(bytes(tail))


def _write_to_console(chunk: bytes) -> None:
    """Forward raw downloader output so its in-place progress lines keep working."""

    stream = sys.stdout
    if stream is None:
        return
    try:
        stream.flush()
        buffer = getattr(stream, "buffer", None)
        if buffer is not None:
            buffer.write(chunk)
            buffer.flush()
        else:
            stream.write(chunk.decode("utf-8", errors="replace"))
            stream.flush()
    except (OSError, ValueError):
        pass


def _output_lines(data: bytes) -> list[str]:
    """Split captured output into non-empty lines, treating progress returns as breaks."""

    text = data.decode("utf-8", errors="replace").replace("\r", "\n")
    return [line.strip() for line in text.split("\n") if line.strip()]


def _track_for_cancel(process: Any) -> None:
    """Let generation cancel stop a running download; the next run resumes it."""

    from acestep.core.generation.cancellation import register_generation_subprocess

    register_generation_subprocess(process)


def _untrack_for_cancel(process: Any) -> None:
    """Stop tracking a finished download process for generation cancel."""

    from acestep.core.generation.cancellation import unregister_generation_subprocess

    unregister_generation_subprocess(process)
