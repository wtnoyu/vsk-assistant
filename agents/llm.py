import json
import os
import random
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import openai
import requests
from openai import DefaultHttpxClient, OpenAI
from openai.lib._pydantic import to_strict_json_schema
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[1]
RETRYABLE_ERRORS = (openai.APIConnectionError, openai.APITimeoutError, openai.RateLimitError, openai.InternalServerError)
SCHEMA_REPAIR_ATTEMPTS = 1
TRUNCATED_RETRY = "Ответ оборвался по лимиту длины. Ответь заново короче: только поля схемы, без повторов и длинных пересказов."
BACKOFF_BASE_S = 1.0
BACKOFF_MAX_S = 30.0
DEFAULT_ANSWER_TIMEOUT_S = 120.0
PREFLIGHT_TIMEOUT_S = 10.0


class LLMError(Exception):
    pass


class LLMDeadlineError(LLMError):
    pass


class LLMTruncatedError(LLMError):
    pass


class LLMSchemaError(LLMError):
    pass


def read_env_file(path):
    values = {}
    path = Path(path)
    if not path.exists():
        return values
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.split(" #", 1)[0].strip().strip('"').strip("'")
        if value:
            values[key.strip()] = value
    return values


def normalize_base_url(url):
    url = (url or "").strip()
    if not url:
        return ""
    scheme, sep, rest = url.partition("://")
    if not sep:
        scheme, rest = "https", url
    rest = re.sub(r"/{2,}", "/", rest).rstrip("/")
    for suffix in ("/chat/completions", "/responses"):
        if rest.endswith(suffix):
            rest = rest[: -len(suffix)]
    return f"{scheme}://{rest}"


def optional_float(value):
    return float(value) if value not in (None, "") else None


def retry_after(error):
    """Пауза в секундах, которую сервер назвал в заголовке Retry-After; None — заголовка нет или в нём не число."""
    response = getattr(error, "response", None)
    value = response.headers.get("retry-after") if response is not None else None
    try:
        return max(0.0, float(value)) if value is not None else None
    except ValueError:
        return None


def backoff_pause(attempt, server_pause=None):
    """Пауза перед повтором: названная сервером, иначе 1–2–4 с… со случайным разбросом 50–100 % (клиенты не повторяют все разом);
    в обоих случаях не больше BACKOFF_MAX_S."""
    if server_pause is not None:
        return min(server_pause, BACKOFF_MAX_S)
    return min(BACKOFF_BASE_S * 2 ** attempt, BACKOFF_MAX_S) * random.uniform(0.5, 1.0)


@dataclass(frozen=True)
class LLMSettings:
    provider: str
    api: str
    base_url: str
    api_key: str
    model: str
    temperature: float | None
    top_p: float | None
    max_tokens: int
    timeout_s: float
    max_retries: int
    stream: bool
    reasoning_effort: str | None
    structured: str
    proxy: str | None
    price_input: float
    price_cached_input: float
    price_output: float
    long_context_threshold: int | None
    price_input_long: float | None
    price_output_long: float | None
    extra_body: dict | None = None
    agent_mode: str = "full"
    answer_timeout_s: float = DEFAULT_ANSWER_TIMEOUT_S

    @classmethod
    def from_env(cls, preset=None):
        env = {**read_env_file(ROOT / ".env"), **(read_env_file(preset) if preset else {}), **os.environ}
        api_key = env.get("LLM_API_KEY") or env.get(env.get("LLM_API_KEY_ENV", ""), "")
        stream = env.get("LLM_STREAM", "false").lower() == "true"
        if stream:
            raise ValueError("LLM_STREAM=true не поддерживается: ответы структурированные и валидируются целиком")
        if not env.get("LLM_MODEL"):
            raise ValueError(f"LLM_MODEL не задан (пресет: {preset})")
        price_input = float(env.get("LLM_PRICE_INPUT_PER_M", 0))
        return cls(
            provider=env.get("LLM_PROVIDER", "openai"),
            api=env.get("LLM_API", "chat"),
            base_url=normalize_base_url(env.get("LLM_BASE_URL", "")),
            api_key=api_key,
            model=env["LLM_MODEL"],
            temperature=optional_float(env.get("LLM_TEMPERATURE")),
            top_p=optional_float(env.get("LLM_TOP_P")),
            max_tokens=int(env.get("LLM_MAX_TOKENS", 2048)),
            timeout_s=float(env.get("LLM_TIMEOUT_S", 60)),
            max_retries=int(env.get("LLM_MAX_RETRIES", 3)),
            stream=stream,
            reasoning_effort=env.get("LLM_REASONING_EFFORT") or None,
            structured=env.get("LLM_STRUCTURED", "json_schema"),
            proxy=env.get("LLM_PROXY") or env.get(env.get("LLM_PROXY_ENV", ""), "") or None,
            price_input=price_input,
            price_cached_input=float(env.get("LLM_PRICE_CACHED_INPUT_PER_M", price_input)),
            price_output=float(env.get("LLM_PRICE_OUTPUT_PER_M", 0)),
            long_context_threshold=int(env["LLM_LONG_CONTEXT_THRESHOLD"]) if env.get("LLM_LONG_CONTEXT_THRESHOLD") else None,
            price_input_long=optional_float(env.get("LLM_PRICE_INPUT_LONG_PER_M")),
            price_output_long=optional_float(env.get("LLM_PRICE_OUTPUT_LONG_PER_M")),
            extra_body=json.loads(env["LLM_EXTRA_BODY"]) if env.get("LLM_EXTRA_BODY") else None,
            agent_mode=env.get("AGENT_MODE", "full"),
            answer_timeout_s=float(env.get("LLM_ANSWER_TIMEOUT_S", DEFAULT_ANSWER_TIMEOUT_S)),
        )

    def public(self):
        data = asdict(self)
        data["api_key"] = "***" if self.api_key else ""
        data["proxy"] = "***" if self.proxy else None
        return data

    def cost(self, usage):
        price_in, price_out, price_cached = self.price_input, self.price_output, self.price_cached_input
        if self.long_context_threshold and usage["input_tokens"] > self.long_context_threshold:
            price_in = self.price_input_long or price_in
            price_out = self.price_output_long or price_out
        cached = min(usage["cached_tokens"], usage["input_tokens"])
        total = (usage["input_tokens"] - cached) * price_in + cached * price_cached + usage["output_tokens"] * price_out
        return round(total / 1_000_000, 8)


def empty_usage():
    return {"input_tokens": 0, "cached_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0}


def detail(obj, first, second):
    inner = getattr(obj, first, None)
    return (getattr(inner, second, None) or 0) if inner is not None else 0


class LLMClient:
    def __init__(self, settings):
        self.settings = settings
        http_client = DefaultHttpxClient(proxy=settings.proxy) if settings.proxy else None
        self._client = OpenAI(
            api_key=settings.api_key or "not-needed",
            base_url=settings.base_url or None,
            timeout=settings.timeout_s,
            max_retries=0,
            http_client=http_client,
        )

    @property
    def label(self):
        return f"{self.settings.provider}/{self.settings.model}"

    def complete(self, step, system, messages, schema, trace):
        messages = list(messages)
        shortened = False
        for repair in range(SCHEMA_REPAIR_ATTEMPTS + 1):
            try:
                text, usage, latency = self._call_with_retries(step, system, messages, schema, trace)
            except LLMTruncatedError as error:
                usage = getattr(error, "usage", empty_usage())
                trace.llm_call(step, self.label, usage, self.settings.cost(usage), 0.0, ok=False, error=str(error))
                if shortened:
                    raise
                shortened = True
                messages.append({"role": "user", "content": TRUNCATED_RETRY})
                text, usage, latency = self._call_with_retries(step, system, messages, schema, trace)
            try:
                result = schema.model_validate_json(text)
            except ValidationError as error:
                trace.llm_call(step, self.label, usage, self.settings.cost(usage), latency, ok=False, error=f"schema: {error.errors()[:3]}", request=messages, response=text)
                if repair == SCHEMA_REPAIR_ATTEMPTS:
                    raise LLMSchemaError(f"{step}: ответ не соответствует схеме {schema.__name__}") from error
                messages += [
                    {"role": "assistant", "content": text},
                    {"role": "user", "content": f"Ответ не прошёл валидацию схемы {schema.__name__}: {error.errors()[:3]}. Верни только корректный JSON по схеме."},
                ]
                continue
            trace.llm_call(step, self.label, usage, self.settings.cost(usage), latency, ok=True, request=messages, response=text)
            return result

    def time_left(self, trace):
        """Сколько секунд осталось на ответ: LLM_ANSWER_TIMEOUT_S от создания трассы (она одна на ответ); None — лимита нет."""
        if self.settings.answer_timeout_s <= 0:
            return None
        return self.settings.answer_timeout_s - (time.monotonic() - trace.started)

    def _call_with_retries(self, step, system, messages, schema, trace):
        for attempt in range(self.settings.max_retries + 1):
            left = self.time_left(trace)
            if left is not None and left <= 0:
                error = f"вышло время на ответ ({self.settings.answer_timeout_s:g} с)"
                trace.llm_call(step, self.label, empty_usage(), 0.0, 0.0, ok=False, error=error)
                raise LLMDeadlineError(f"{step}: {error}")
            timeout = self.settings.timeout_s if left is None else min(self.settings.timeout_s, left)
            started = time.perf_counter()
            try:
                if self.settings.api == "responses":
                    text, usage = self._call_responses(system, messages, schema, timeout)
                else:
                    text, usage = self._call_chat(system, messages, schema, timeout)
                return text, usage, time.perf_counter() - started
            except RETRYABLE_ERRORS as error:
                trace.llm_call(step, self.label, empty_usage(), 0.0, time.perf_counter() - started, ok=False, error=f"{type(error).__name__}: {error}")
                if attempt == self.settings.max_retries:
                    raise LLMError(f"{step}: {type(error).__name__} после {attempt + 1} попыток") from error
                pause, left = backoff_pause(attempt, retry_after(error)), self.time_left(trace)
                time.sleep(pause if left is None else max(0.0, min(pause, left)))
            except openai.APIStatusError as error:
                trace.llm_call(step, self.label, empty_usage(), 0.0, time.perf_counter() - started, ok=False, error=f"{type(error).__name__}: {error}")
                raise LLMError(f"{step}: {type(error).__name__} {error.status_code}") from error

    def _call_responses(self, system, messages, schema, timeout):
        s = self.settings
        kwargs = {
            "model": s.model,
            "instructions": system,
            "input": messages,
            "max_output_tokens": s.max_tokens,
            "timeout": timeout,
            "store": False,
            "text": {"format": {"type": "json_schema", "name": schema.__name__, "schema": to_strict_json_schema(schema), "strict": True}},
        }
        if s.reasoning_effort:
            kwargs["reasoning"] = {"effort": s.reasoning_effort}
        else:
            kwargs.update({k: v for k, v in (("temperature", s.temperature), ("top_p", s.top_p)) if v is not None})
        response = self._client.responses.create(**kwargs)
        u = response.usage
        usage = {
            "input_tokens": u.input_tokens if u else 0,
            "cached_tokens": detail(u, "input_tokens_details", "cached_tokens"),
            "output_tokens": u.output_tokens if u else 0,
            "reasoning_tokens": detail(u, "output_tokens_details", "reasoning_tokens"),
        }
        if response.status == "incomplete":
            reason = getattr(response.incomplete_details, "reason", "unknown")
            error = LLMTruncatedError(f"ответ не завершён: {reason}, output_tokens={usage['output_tokens']}")
            error.usage = usage
            raise error
        return response.output_text or "", usage

    def _call_chat(self, system, messages, schema, timeout):
        s = self.settings
        if s.structured == "json_schema":
            response_format = {"type": "json_schema", "json_schema": {"name": schema.__name__, "schema": to_strict_json_schema(schema), "strict": True}}
        else:
            response_format = {"type": "json_object"}
            system = f"{system}\n\nВерни только JSON по этой JSON-схеме:\n{json.dumps(to_strict_json_schema(schema), ensure_ascii=False)}"
        kwargs = {
            "model": s.model,
            "messages": [{"role": "system", "content": system}, *messages],
            "response_format": response_format,
            "max_tokens": s.max_tokens,
            "timeout": timeout,
        }
        kwargs.update({k: v for k, v in (("temperature", s.temperature), ("top_p", s.top_p), ("reasoning_effort", s.reasoning_effort)) if v is not None})
        if s.extra_body:
            kwargs["extra_body"] = s.extra_body
        response = self._client.chat.completions.create(**kwargs)
        if not response.choices:
            raise LLMError("пустой ответ: нет choices")
        choice = response.choices[0]
        u = response.usage
        usage = {
            "input_tokens": u.prompt_tokens if u else 0,
            "cached_tokens": detail(u, "prompt_tokens_details", "cached_tokens"),
            "output_tokens": u.completion_tokens if u else 0,
            "reasoning_tokens": detail(u, "completion_tokens_details", "reasoning_tokens"),
        }
        if choice.finish_reason == "length":
            error = LLMTruncatedError(f"ответ обрезан по max_tokens={s.max_tokens}")
            error.usage = usage
            raise error
        return choice.message.content or "", usage

    def preflight(self, min_context=None):
        """Проверка перед первым вопросом. Возвращает список проблем — только то, что известно точно: сервер модели не отвечает,
        ключ не принят (401), модели нет в Ollama, у Ollama окно контекста меньше, чем нужно стратегии (запрос длиннее окна сервер
        молча обрезает, и ответы портятся без единой ошибки). Чего проверить нельзя — сервер не отдаёт список моделей или размер окна,
        у других провайдеров имя модели в списке может отличаться от имени в запросе — проблемой не считается."""
        s = self.settings
        ollama = s.provider == "ollama"
        try:
            ids = self._model_ids()
        except openai.APIConnectionError:
            return [f"сервер модели не отвечает по адресу {s.base_url}" + (" — запустите ollama serve" if ollama else "")]
        except openai.AuthenticationError:
            return ["сервер модели не принял ключ (LLM_API_KEY)"]
        except openai.APIError:
            ids = []
        if ollama and ids and s.model not in ids and f"{s.model}:latest" not in ids:
            return [f"модели {s.model} нет в Ollama — выполните ollama pull {s.model}"]
        if ollama and min_context:
            context = self._ollama_context()
            if context is not None and context < min_context:
                return [f"окно контекста Ollama — {context} токенов, стратегии нужно не меньше {min_context}: более длинный запрос сервер молча обрежет. "
                        f"Задайте переменную OLLAMA_CONTEXT_LENGTH (не меньше {min_context}) и перезапустите ollama serve"]
        return []

    def _model_ids(self):
        return [m.id for m in self._client.models.list(timeout=min(self.settings.timeout_s, PREFLIGHT_TIMEOUT_S))]

    def _ollama_context(self):
        """Окно контекста, с которым Ollama держит модель в памяти (запрос без текста только загружает модель); None — узнать не удалось."""
        root = self.settings.base_url.removesuffix("/v1")
        try:
            requests.post(f"{root}/api/generate", json={"model": self.settings.model, "stream": False}, timeout=self.settings.timeout_s)
            running = requests.get(f"{root}/api/ps", timeout=PREFLIGHT_TIMEOUT_S).json().get("models", [])
        except (requests.RequestException, ValueError):
            return None
        return next((m.get("context_length") for m in running if self.settings.model in (m.get("name"), m.get("model"))), None)
