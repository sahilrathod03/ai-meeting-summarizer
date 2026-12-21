import os
from pathlib import Path


def get_env(key: str, default: str | None = None) -> str:
    value = os.getenv(key, default)
    if value is None:
        raise RuntimeError(f"Missing required environment variable: {key}")
    return value


def load_env_file(path: str | os.PathLike[str] | None = None) -> None:
    env_path = (
        Path(path)
        if path is not None
        else Path(__file__).resolve().parent.parent / ".env"
    )
    if not env_path.is_file():
        return
    try:
        with env_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                if "=" in line:
                    k, v = line.split("=", 1)
                    os.environ.setdefault(k.strip(), v.strip())
    except OSError:
        # If .env can't be read, silently continue; explicit get_env will guard
        pass
