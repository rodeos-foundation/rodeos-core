import json
from datetime import datetime, timezone
from . import __name__ as _unused
from ..config import settings

def write_audit(event: str, actor: str = "system", details: dict | None = None):
    settings.audit_dir.mkdir(parents=True, exist_ok=True)
    path = settings.audit_dir / "events.jsonl"
    entry = {"timestamp":datetime.now(timezone.utc).isoformat(),"event":event,"actor":actor,"details":details or {}}
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
