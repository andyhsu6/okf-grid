"""Cross-platform daemon service manager for ``okf-grid`` (launchd / systemd)."""

from __future__ import annotations

import os
import plistlib
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Literal

from okf_grid.yaml_io import atomic_write_text

ServiceManager = Literal["launchd", "systemd"]

LAUNCHD_LABEL = "io.okf-grid.daemon"
SYSTEMD_UNIT_NAME = "okf-grid.service"

_LAUNCHD_TARGET = Path("Library") / "LaunchAgents" / f"{LAUNCHD_LABEL}.plist"
_SYSTEMD_TARGET = Path(".config") / "systemd" / "user" / SYSTEMD_UNIT_NAME


def detect_service_manager(
    manager: Literal["auto", "launchd", "systemd"] = "auto",
) -> ServiceManager:
    """Resolve the service manager to use, honouring an explicit override."""

    if manager == "launchd":
        return "launchd"
    if manager == "systemd":
        return "systemd"
    if manager != "auto":
        raise ValueError(f"Unsupported service manager: {manager!r}")
    if sys.platform == "darwin":
        return "launchd"
    if sys.platform.startswith("linux"):
        return "systemd"
    raise RuntimeError(f"Unsupported platform for service installation: {sys.platform!r}")


def _default_executable() -> str:
    found = shutil.which("okf-grid")
    if found:
        return found
    return str(Path(sys.executable).parent / "okf-grid")


def _systemd_quote(value: str) -> str:
    """Quote a single ExecStart argument for systemd (no ``$VAR`` expansion)."""

    escaped = (
        value.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("%", "%%")
        .replace("$", "$$")
    )
    return f'"{escaped}"'


def _systemd_path(value: str) -> str:
    """Escape a raw systemd path value (``WorkingDirectory=`` keeps spaces verbatim)."""

    return value.replace("%", "%%")


def _reject_line_breaks(value: str, field: str) -> str:
    """Reject newline/CR characters that could inject extra unit-file lines."""

    if "\n" in value or "\r" in value:
        raise ValueError(f"{field} must not contain newline or carriage return: {value!r}")
    return value


def _render_launchd(
    vault_root: Path, host: str, port: int, executable: str
) -> str:
    payload: dict[str, Any] = {
        "Label": LAUNCHD_LABEL,
        "ProgramArguments": [
            executable,
            "serve",
            "--kb",
            str(vault_root),
            "--transport",
            "streamable-http",
            "--host",
            host,
            "--port",
            str(port),
            "--stateless",
        ],
        "WorkingDirectory": str(vault_root),
        "RunAtLoad": True,
        "KeepAlive": True,
        "StandardOutPath": str(vault_root / ".index" / "daemon.stdout.log"),
        "StandardErrorPath": str(vault_root / ".index" / "daemon.stderr.log"),
    }
    return plistlib.dumps(payload, fmt=plistlib.FMT_XML, sort_keys=True).decode("utf-8")


def _render_systemd(
    vault_root: Path, host: str, port: int, executable: str
) -> str:
    argv = [
        executable,
        "serve",
        "--kb",
        str(vault_root),
        "--transport",
        "streamable-http",
        "--host",
        host,
        "--port",
        str(port),
        "--stateless",
    ]
    exec_start = " ".join(_systemd_quote(arg) for arg in argv)
    lines = [
        "[Unit]",
        "Description=okf-grid knowledge base daemon",
        "After=network.target",
        "",
        "[Service]",
        "Type=simple",
        f"WorkingDirectory={_systemd_path(str(vault_root))}",
        f"ExecStart={exec_start}",
        "Restart=on-failure",
        "RestartSec=3",
        "",
        "[Install]",
        "WantedBy=default.target",
        "",
    ]
    return "\n".join(lines)


def render_service_definition(
    manager: ServiceManager,
    vault_root: Path,
    host: str = "127.0.0.1",
    port: int = 18765,
    executable: str | None = None,
) -> tuple[Path, str]:
    """Render a service definition for ``manager``; return ``(target, content)``."""

    root = Path(vault_root).expanduser().resolve()
    exe = executable if executable is not None else _default_executable()
    _reject_line_breaks(str(root), "vault_root")
    _reject_line_breaks(exe, "executable")

    if manager == "launchd":
        return Path.home() / _LAUNCHD_TARGET, _render_launchd(root, host, port, exe)
    if manager == "systemd":
        return Path.home() / _SYSTEMD_TARGET, _render_systemd(root, host, port, exe)
    raise ValueError(f"Unsupported service manager: {manager!r}")


def _run(argv: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        argv,
        shell=False,
        capture_output=True,
        text=True,
        check=False,
    )


def install_service(
    manager: Literal["auto", "launchd", "systemd"],
    vault_root: Path,
    host: str = "127.0.0.1",
    port: int = 18765,
    executable: str | None = None,
) -> dict[str, Any]:
    """Render, install, and (best-effort) start the daemon service."""

    resolved = detect_service_manager(manager)
    path, content = render_service_definition(
        resolved, vault_root, host=host, port=port, executable=executable
    )
    atomic_write_text(path, content)

    uid = os.getuid()
    command_results: list[dict[str, Any]] = []

    def record(argv: list[str]) -> subprocess.CompletedProcess[str]:
        proc = _run(argv)
        command_results.append(
            {
                "argv": argv,
                "returncode": proc.returncode,
                "stderr": (proc.stderr or "").strip(),
            }
        )
        return proc

    if resolved == "launchd":
        # Ensure the log directory referenced by the plist exists (best effort).
        try:
            (Path(vault_root).expanduser().resolve() / ".index").mkdir(
                parents=True, exist_ok=True
            )
        except OSError:
            pass
        record(["launchctl", "bootout", f"gui/{uid}", str(path)])
        final = record(["launchctl", "bootstrap", f"gui/{uid}", str(path)])
    else:
        record(["systemctl", "--user", "daemon-reload"])
        final = record(["systemctl", "--user", "enable", "--now", SYSTEMD_UNIT_NAME])

    return {
        "manager": resolved,
        "path": str(path),
        "installed": final.returncode == 0,
        "commands": [item["argv"] for item in command_results],
        "command_results": command_results,
    }


def uninstall_service(
    manager: Literal["auto", "launchd", "systemd"] = "auto",
) -> dict[str, Any]:
    """Stop the daemon service and remove its definition file."""

    resolved = detect_service_manager(manager)
    uid = os.getuid()
    commands: list[list[str]] = []

    if resolved == "launchd":
        path = Path.home() / _LAUNCHD_TARGET
        bootout = ["launchctl", "bootout", f"gui/{uid}", str(path)]
        _run(bootout)
        commands.append(bootout)
    else:
        path = Path.home() / _SYSTEMD_TARGET
        disable_cmd = ["systemctl", "--user", "disable", "--now", SYSTEMD_UNIT_NAME]
        _run(disable_cmd)
        commands.append(disable_cmd)

    removed = False
    if path.exists():
        try:
            path.unlink()
            removed = True
        except OSError:
            removed = False

    if resolved == "systemd":
        reload_cmd = ["systemctl", "--user", "daemon-reload"]
        _run(reload_cmd)
        commands.append(reload_cmd)

    return {
        "manager": resolved,
        "path": str(path),
        "removed": removed,
        "commands": commands,
    }


def service_status(
    manager: Literal["auto", "launchd", "systemd"] = "auto",
) -> dict[str, Any]:
    """Report whether the daemon service is installed and currently active."""

    resolved = detect_service_manager(manager)
    uid = os.getuid()

    if resolved == "launchd":
        path = Path.home() / _LAUNCHD_TARGET
        result = _run(["launchctl", "print", f"gui/{uid}/{LAUNCHD_LABEL}"])
        installed = path.exists()
        active = result.returncode == 0
        details = (result.stdout or result.stderr or "").strip()
    else:
        path = Path.home() / _SYSTEMD_TARGET
        result = _run(["systemctl", "--user", "is-active", SYSTEMD_UNIT_NAME])
        installed = path.exists()
        stdout = (result.stdout or "").strip()
        active = result.returncode == 0 and stdout.splitlines()[:1] == ["active"]
        details = stdout or (result.stderr or "").strip()

    return {
        "manager": resolved,
        "name": SYSTEMD_UNIT_NAME if resolved == "systemd" else LAUNCHD_LABEL,
        "path": str(path),
        "installed": installed,
        "active": active,
        "details": details,
    }


__all__ = [
    "LAUNCHD_LABEL",
    "SYSTEMD_UNIT_NAME",
    "ServiceManager",
    "detect_service_manager",
    "install_service",
    "render_service_definition",
    "service_status",
    "uninstall_service",
]
