import json
import os
import tempfile
from dataclasses import asdict
from pathlib import Path
from dotenv import load_dotenv
from .state import Run, Step

load_dotenv()

RUNS_DIR = Path(os.getenv("RUNS_DIR", "runs"))


def _ensure_dir() -> Path:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    return RUNS_DIR


def _path(run_id: str) -> Path:
    safe_id = Path(run_id).name
    return _ensure_dir() / f"{safe_id}.json"


def save(run: Run) -> None:
    target = _path(run.run_id)
    payload = json.dumps(asdict(run), ensure_ascii=False, indent=2)
    fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=f".{run.run_id}_", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, target)
    except Exception:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)
        raise


def load(run_id: str) -> Run | None:
    target = _path(run_id)
    if not target.exists():
        return None
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
        steps = [Step(**s) for s in raw.pop("steps", [])]
        return Run(**raw, steps=steps)
    except Exception:
        return None


def list_runs(status: str | None = None) -> list[Run]:
    _ensure_dir()
    runs: list[Run] = []
    for p in RUNS_DIR.glob("*.json"):
        r = load(p.stem)
        if r is not None:
            if status is None or r.status == status:
                runs.append(r)
    runs.sort(key=lambda r: r.updated_at or r.created_at or "", reverse=True)
    return runs