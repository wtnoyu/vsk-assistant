import json
from pathlib import Path

EVALS_DIR = Path(__file__).resolve().parent
PERSONAS_DIR = EVALS_DIR / "personas"
CASES_PATH = EVALS_DIR / "cases.json"

CATEGORIES = {
    "faq", "conditions", "procedure", "multi", "colloquial", "ambiguous", "conflict",
    "not_in_data", "off_topic", "trap", "profile", "dialog",
}
STATUSES = {"answered", "partial", "not_found", "off_topic", "clarify"}


def load_persona(persona_id):
    if not persona_id:
        return None
    path = PERSONAS_DIR / f"{persona_id}.json"
    if not path.exists():
        raise FileNotFoundError(f"Профиль '{persona_id}' не найден в {PERSONAS_DIR}")
    return json.loads(path.read_text(encoding="utf-8"))


def render_profile(persona):
    if not persona or not persona.get("has_profile"):
        return None
    p = persona["profile"]
    car = p["car"]
    return "\n".join([
        f"Имя: {p['name']}, возраст: {p['age']}, город: {p['city']}, стаж: {p['driving_experience_years']} лет",
        f"Автомобиль: {car['model']}, {car['year']} года выпуска, {car['financing']}",
        f"Полисы: {', '.join(p['policies'])}",
        f"Заметки: {p['notes']}",
    ])


def load_cases(path=CASES_PATH):
    return json.loads(Path(path).read_text(encoding="utf-8"))["cases"]


def client_session(persona):
    """Сессия клиента в базе ВСК: идентификатор берётся из входа в систему (здесь — из персоны), а не из слов клиента.
    Сессия видит только строки своего клиента; у анонима (нет записи) — ничего."""
    from agents.clients import ClientDB

    client_id = (persona or {}).get("record", {}).get("client_id")
    return ClientDB(PERSONAS_DIR).session(client_id)


def client_record(persona):
    return client_session(persona).record()
