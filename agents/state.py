import json
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

STATE_DIR = Path(__file__).resolve().parents[1] / "state"
WRITE_LOCK = threading.Lock()


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Trace:
    def __init__(self, path=None, **context):
        self.path = Path(path) if path else None
        self.context = context
        self.events = []
        self.started = time.monotonic()

    def llm_call(self, step, model, usage, cost, latency, ok, error=None, request=None, response=None):
        self.events.append({
            "type": "llm", "step": step, "model": model, **usage, "cost_usd": cost,
            "latency_s": round(latency, 3), "ok": ok, "error": error, "request": request, "response": response,
        })

    def tool_call(self, step, action, result, ok):
        self.events.append({"type": "tool", "step": step, "action": action, "result": result, "ok": ok})

    def note(self, step, **data):
        self.events.append({"type": "note", "step": step, **data})

    def totals(self):
        llm = [e for e in self.events if e["type"] == "llm"]
        return {
            "llm_calls": len(llm),
            "tool_calls": sum(e["type"] == "tool" for e in self.events),
            "input_tokens": sum(e["input_tokens"] for e in llm),
            "cached_tokens": sum(e["cached_tokens"] for e in llm),
            "output_tokens": sum(e["output_tokens"] for e in llm),
            "reasoning_tokens": sum(e["reasoning_tokens"] for e in llm),
            "cost_usd": round(sum(e["cost_usd"] for e in llm), 6),
            "llm_latency_s": round(sum(e["latency_s"] for e in llm), 3),
        }

    def flush(self):
        if not self.path:
            return
        lines = "".join(json.dumps({"ts": now(), **self.context, **event}, ensure_ascii=False) + "\n" for event in self.events)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with WRITE_LOCK, self.path.open("a", encoding="utf-8") as f:
            f.write(lines)
        self.events = []


class SessionStore:
    def __init__(self, state_dir=STATE_DIR):
        self.dir = Path(state_dir) / "sessions"

    def new(self, persona_id=None):
        return {"id": uuid.uuid4().hex[:12], "persona": persona_id, "created_at": now(), "turns": []}

    def load(self, session_id):
        path = self.dir / f"{session_id}.json"
        if not path.exists():
            raise FileNotFoundError(f"Сессия {session_id} не найдена в {self.dir}")
        return json.loads(path.read_text(encoding="utf-8"))

    def save(self, session):
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / f"{session['id']}.json").write_text(json.dumps(session, ensure_ascii=False, indent=1), encoding="utf-8")


class MemoryStore:
    def __init__(self, state_dir=STATE_DIR):
        self.dir = Path(state_dir) / "memory"

    def read(self, session_id):
        path = self.dir / f"{session_id}.md"
        return path.read_text(encoding="utf-8") if path.exists() else ""

    def add_facts(self, session_id, facts):
        existing = self.read(session_id)
        new = [f for f in dict.fromkeys(facts) if f and f"- {f}\n" not in existing]
        if not new:
            return
        self.dir.mkdir(parents=True, exist_ok=True)
        header = "" if existing else f"# Память диалога {session_id}\n\n## Факты о пользователе\n"
        with (self.dir / f"{session_id}.md").open("a", encoding="utf-8") as f:
            f.write(header + "".join(f"- {fact}\n" for fact in new))


def traces_path(state_dir=STATE_DIR):
    return Path(state_dir) / "traces" / f"{datetime.now(timezone.utc):%Y-%m-%d}.jsonl"
