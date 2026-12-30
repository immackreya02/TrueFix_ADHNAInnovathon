"""One-command launcher for TrueFix Ground Control Station.

Usage:
    python run.py
Then open http://127.0.0.1:8000 in your browser (works 100% offline).
"""

from __future__ import annotations

from pathlib import Path

import uvicorn
import yaml


def main() -> None:
    root = Path(__file__).resolve().parent
    cfg = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))
    host = str(cfg["app"]["host"])
    port = int(cfg["app"]["port"])
    print(f"\n  TrueFix GCS running locally at: http://{host}:{port}")
    print("  Offline mode: zero internet / zero API keys required.\n")
    uvicorn.run("server.app:app", host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
