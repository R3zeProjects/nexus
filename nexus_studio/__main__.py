"""CLI entrypoint for Nexus Code (nexus-studio)."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import threading
import time
import webbrowser

from . import __app_name__, __version__
from .config import StudioConfig


def _open_app_window(url: str) -> None:
    """Open Nexus Code in a clean frameless desktop app window (Edge/Chrome --app) or browser."""
    time.sleep(0.5)
    if os.name == "nt":
        for exe in (
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        ):
            if os.path.exists(exe):
                try:
                    subprocess.Popen([exe, f"--app={url}", "--window-size=1440,900"])
                    return
                except Exception:
                    pass
    elif shutil.which("google-chrome") or shutil.which("chromium"):
        exe = shutil.which("google-chrome") or shutil.which("chromium")
        if exe:
            subprocess.Popen([exe, f"--app={url}", "--window-size=1440,900"])
            return
    webbrowser.open(url)


def main(argv: list[str] | None = None, *, prog: str | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog=prog,
        description=f"{__app_name__} v{__version__} — Universal AI IDE & Multimodal Creative Studio",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--workspace", default=os.getcwd(), help="Project folder to open in Code IDE")
    parser.add_argument("--data-dir", default=None, help="Directory for studio assets, chats & config")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open desktop window")
    args = parser.parse_args(argv)

    # Help, invalid flags and missing extras must not start Studio or persist configuration.
    try:
        from .server import create_server
    except ImportError as exc:
        print(f"Cannot load Nexus Studio: {exc}", file=sys.stderr)
        if isinstance(exc, ModuleNotFoundError) and exc.name in {"numpy", "PIL", "scipy"}:
            print(
                'Install Studio dependencies in this environment:\n'
                'python -m pip install "numpy>=1.24" "Pillow>=10.0" "scipy>=1.11"',
                file=sys.stderr,
            )
        return 1

    cfg = StudioConfig.load(data_dir=args.data_dir, workspace_dir=args.workspace)
    cfg.host = args.host
    cfg.port = args.port
    cfg.save()

    server = create_server(cfg)
    url = f"http://{cfg.host}:{cfg.port}"
    print(f"[{__app_name__} v{__version__}] Running at {url}")
    print(f"  Workspace : {cfg.workspace_dir}")
    print(f"  Data/Assets: {cfg.data_dir}")
    print("  Press Ctrl+C to stop.")

    if not args.no_browser:
        threading.Thread(target=_open_app_window, args=(url,), daemon=True).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Nexus Code...")
        server.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
