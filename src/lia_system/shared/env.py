from __future__ import annotations

from pathlib import Path


def load_env_files(component: str) -> None:
    """Load .env files for a component. No-op if python-dotenv is not installed."""
    try:
        from dotenv import load_dotenv
        load_dotenv(Path(".env"), override=False)
        load_dotenv(Path(f"{component}/.env"), override=False)
    except ImportError:
        pass
