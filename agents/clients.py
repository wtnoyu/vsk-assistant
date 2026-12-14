import json
from datetime import date
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

PERSONAS_DIR = Path(__file__).resolve().parents[1] / "evals" / "personas"


class AccessDenied(Exception):
    pass


class Deductible(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["unconditional"]
    amount: int
    risk: str


class Car(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model: str
    year: int


class Contract(BaseModel):
    """Договор в типизированной записи клиента (версия 2): числа, даты и коды вместо строк record."""
    model_config = ConfigDict(extra="forbid")
    product: Literal["kasko", "osago", "kkm"]
    program: str | None = None
    number: str
    status: Literal["active", "expired", "terminated"]
    concluded_at: date
    start: date
    end: date
    rules: str | None = None
    sum_insured: int | None = None
    deductible: Deductible | None = None
    risks: list[str] | None = None
    territory: Literal["RU"] | None = None
    drivers: list[str] = []
    payment_form: Literal["repair_by_referral", "cash"] | None = None
    credit: bool | None = None
    beneficiary: Literal["bank", "owner"] | None = None
    car: Car | None = None


class Claim(BaseModel):
    model_config = ConfigDict(extra="forbid")
    date: date
    contract: str
    event: str
    status: Literal["settled_repair", "settled_payment_to_victim", "open", "refused"]


class TypedRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")
    client_id: str
    contracts: list[Contract]
    claims: list[Claim] = []


class ClientDB:
    """Тестовая база клиентов ВСК (записи record и typed вымышленных персон evals/personas) с политикой доступа на уровне строк:
    сессия видит только строки своего клиента (client_id = клиент сессии) и только на чтение. Методов записи нет."""

    def __init__(self, personas_dir=PERSONAS_DIR):
        self.clients, self.policies, self.claims, self.typed = {}, [], [], {}
        for path in sorted(Path(personas_dir).glob("*.json")):
            persona = json.loads(path.read_text(encoding="utf-8"))
            record = persona.get("record")
            if not record:
                continue
            client_id = record["client_id"]
            self.clients[client_id] = {"client_id": client_id}
            self.policies += [{"client_id": client_id, **p} for p in record["policies"]]
            self.claims += [{"client_id": client_id, **c} for c in record.get("claims", [])]
            if persona.get("typed"):
                self.typed[client_id] = TypedRecord.model_validate(persona["typed"])

    def session(self, client_id):
        """Представление базы для сессии клиента. None — клиент не идентифицирован: строк не видно."""
        return ClientSession(self, client_id)


class ClientSession:
    def __init__(self, db, client_id):
        self.db = db
        self.client_id = client_id if client_id in db.clients else None

    def rows(self, table):
        return [{k: v for k, v in row.items() if k != "client_id"} for row in table if row["client_id"] == self.client_id]

    def check(self, client_id):
        if client_id is not None and client_id != self.client_id:
            raise AccessDenied("Доступ только к данным клиента текущей сессии.")

    def record(self, client_id=None):
        """Запись клиента сессии. Запрос чужого client_id — отказ, даже если такой клиент есть."""
        self.check(client_id)
        if self.client_id is None:
            return None
        return {"client_id": self.client_id, "policies": self.rows(self.db.policies), "claims": self.rows(self.db.claims)}

    def typed(self, client_id=None):
        """Типизированная запись клиента сессии (версия 2). Запрос чужого client_id — отказ; без входа — None."""
        self.check(client_id)
        if self.client_id is None:
            return None
        return self.db.typed.get(self.client_id)
