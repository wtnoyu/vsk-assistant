from datetime import date
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, model_validator

REGISTRY_PATH = Path(__file__).parent / "sources.yaml"
TEMPLATE_NAMES = ("product_page", "client_info", "case_cards", "generic")


class Meta(BaseModel):
    site: str
    reviewed_at: date
    review_max_age_days: int


class Source(BaseModel):
    id: str
    name: str
    path: str
    scope: Literal["core", "extra", "skip"]
    reviewed_at: date
    route_id: int | None = None
    template: Literal["product_page", "client_info", "case_cards", "generic"] | None = None
    collection: str | None = None
    route_filter_field: str | None = None
    select: list[str] = []
    duplicate_of: list[str] = []
    reason: str | None = None
    note: str | None = None

    @model_validator(mode="after")
    def check_consistency(self):
        if self.scope == "skip" and not self.reason:
            raise ValueError(f"{self.id}: для scope=skip нужен reason")
        if self.scope != "skip" and not self.template:
            raise ValueError(f"{self.id}: для scope={self.scope} нужен template")
        if self.template == "product_page" and self.route_id is None:
            raise ValueError(f"{self.id}: шаблону product_page нужен route_id")
        if self.template in ("client_info", "case_cards") and not self.select:
            raise ValueError(f"{self.id}: шаблону {self.template} нужен select")
        if self.template == "generic" and not self.collection:
            raise ValueError(f"{self.id}: шаблону generic нужен collection")
        if self.route_filter_field and self.route_id is None:
            raise ValueError(f"{self.id}: route_filter_field без route_id")
        return self


class Ignore(BaseModel):
    prefix: str
    reason: str


class Registry(BaseModel):
    meta: Meta
    sources: list[Source]
    ignore: list[Ignore]

    @model_validator(mode="after")
    def check_unique_ids(self):
        ids = [s.id for s in self.sources]
        duplicates = {i for i in ids if ids.count(i) > 1}
        if duplicates:
            raise ValueError(f"повторяющиеся id источников: {sorted(duplicates)}")
        known = set(ids)
        for source in self.sources:
            missing = set(source.duplicate_of) - known
            if missing:
                raise ValueError(f"{source.id}: duplicate_of ссылается на неизвестные id {sorted(missing)}")
        return self

    def by_scope(self, *scopes):
        return [s for s in self.sources if s.scope in scopes]

    def get(self, source_id):
        return next(s for s in self.sources if s.id == source_id)

    def classify(self, path):
        for source in self.sources:
            if source.path == path:
                return source
        for rule in self.ignore:
            if path == rule.prefix or path.startswith(rule.prefix.rstrip("/") + "/") or (rule.prefix.endswith("/") and path.startswith(rule.prefix)):
                return rule
        return None


def load_registry(path=REGISTRY_PATH):
    return Registry.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")))
