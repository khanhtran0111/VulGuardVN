"""Local LLM client with hash cache (plan P4 step 1, §6.6).

Since 2026-12-02 the LLM layer runs on a local llama.cpp server (`llama-server`, OpenAI-compatible
`/v1/chat/completions`) instead of the OpenRouter API: no API key, no money spent. Start the server with
`python -m v2.scripts.run_llm_server start`; the client checks that it serves the configured model (alias + GGUF file)
before the first call.
- Configuration (llm.yaml): Qwen3.5-4B Q4_K_M, thinking off (chat_template_kwargs.enable_thinking=false),
  temperature=0, seed=42, JSON-schema output (llama.cpp turns the schema into a grammar = constrained decoding).
- Cache: append-only `artifacts/{dataset}/llm/llm_cache.jsonl`, key = sha256(model|backend|prompt_hash|messages|params),
  backend = server + GGUF file + KV-cache type. A key already in the cache is never re-requested (resume). Failed calls
  are not cached (retried next run). Entries of the earlier gpt-oss-20b runs (OpenRouter) keep their own keys.
- Retry with exponential backoff, one request per server slot, token/latency logging; cost_usd is always 0.
- Mock mode (VG2_LLM_MOCK=1 or --mock): deterministic offline answers for smoke tests, separate cache file.
"""
from __future__ import annotations

import asyncio
import datetime as dt
import hashlib
import json
import os
import random
import re
import threading
import time
from pathlib import Path

import httpx
import jsonschema

from ..config import dataset_dir, get_logger, load_config, resolve_project_path

log = get_logger("p4.client")


def mock_mode() -> bool:
    return os.getenv("VG2_LLM_MOCK", "").strip() in {"1", "true", "yes"}


def cache_path(dataset: str) -> Path:
    name = "llm_cache.mock.jsonl" if mock_mode() else "llm_cache.jsonl"
    return dataset_dir(dataset, "llm") / name


def cache_key(model: str, provider: dict, prompt_hash: str, messages: list[dict], params: dict) -> str:
    blob = "|".join([model, json.dumps(provider, sort_keys=True), prompt_hash,
                     json.dumps(messages, sort_keys=True, ensure_ascii=False), json.dumps(params, sort_keys=True)])
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def close_brackets(text: str) -> str | None:
    """Append the closing brackets a provider dropped at the end of an otherwise complete JSON answer
    (seen 2026-11-27 with gpt-oss-120b on google-vertex: the final '}' is missing). Only when the text ends outside a
    string and every bracket seen so far matches; returns None when there is nothing safe to close."""
    start = text.find("{")
    if start < 0:
        return None
    stack, in_string, escaped = [], False, False
    for ch in text[start:]:
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
        elif ch == '"':
            in_string = True
        elif ch in "{[":
            stack.append("}" if ch == "{" else "]")
        elif ch in "}]":
            if not stack or stack[-1] != ch:
                return None
            stack.pop()
    if in_string or not stack:
        return None
    body = text[start:].rstrip()
    if body.endswith(","):
        body = body[:-1]
    return body + "".join(reversed(stack))


def parse_json(content: str | None, schema: dict) -> tuple[dict | None, str | None]:
    """Parse + validate against the JSON schema. Last resort: close dropped trailing brackets (the repaired payload
    must still validate, so a half-written answer is never accepted); error is then 'repaired'."""
    if not content:
        return None, "empty"
    text = content.strip()
    candidates = [text]
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match and match.group(0) != text:
        candidates.append(match.group(0))
    error = None
    for candidate in candidates:
        try:
            payload = json.loads(candidate)
            jsonschema.validate(payload, schema)
            return payload, None
        except Exception as exc:  # noqa: BLE001
            error = error or str(exc)[:200]
    closed = close_brackets(text)
    if closed is not None:
        try:
            payload = json.loads(closed)
            jsonschema.validate(payload, schema)
            return payload, "repaired"
        except Exception:  # noqa: BLE001
            pass
    return None, error


class LLMCache:
    """In-memory view of one dataset's cache file, with append-only persistence."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.entries: dict[str, dict] = {}
        self.lock = threading.Lock()
        if path.exists():
            with path.open(encoding="utf-8") as handle:
                for line in handle:
                    try:
                        entry = json.loads(line)
                        self.entries[entry["key"]] = entry
                    except Exception:
                        continue

    def get(self, key: str) -> dict | None:
        return self.entries.get(key)

    def put(self, entry: dict) -> None:
        with self.lock:
            self.entries[entry["key"]] = entry
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(entry, ensure_ascii=False) + "\n")


class LLMServerError(RuntimeError):
    """The local LLM server is down or serves another model: stop the run (nothing is cached for failed calls)."""


def server_root(cfg: dict) -> str:
    url = cfg["base_url"].rstrip("/")
    return url[:-3] if url.endswith("/v1") else url


def model_file(cfg: dict, model: str) -> Path:
    spec = (cfg.get("models") or {}).get(model)
    if not spec:
        raise ValueError(f"model {model!r} is not listed under `models` in configs/llm.yaml")
    return resolve_project_path(spec["file"])


def server_hint(cfg: dict, model: str, action: str = "start") -> str:
    flag = "" if model == cfg["model"] else f" --model {model}"
    return f".venv/bin/python -m v2.scripts.run_llm_server {action}{flag}"


def check_server(cfg: dict, model: str) -> dict:
    """GET /props + /v1/models: the server must be up and serve `model` (alias) from the configured GGUF file."""
    root = server_root(cfg)
    try:
        props = httpx.get(root + "/props", timeout=10).json()
        served = [m.get("id") for m in httpx.get(root + "/v1/models", timeout=10).json().get("data", [])]
    except Exception as exc:  # noqa: BLE001
        raise LLMServerError(f"no LLM server at {root} ({exc.__class__.__name__}) - start it: "
                             f"{server_hint(cfg, model)}") from None
    want = model_file(cfg, model).name
    have = Path(str(props.get("model_path") or "")).name
    if model not in served or have != want:
        raise LLMServerError(f"the server at {root} serves {served} ({have}), expected {model} ({want}) - "
                             f"{server_hint(cfg, model, 'restart')}")
    return props


class LLMClient:
    def __init__(self, dataset: str, cfg: dict | None = None, model: str | None = None, max_tokens: int | None = None,
                 response_format: str | None = None) -> None:
        self.cfg = cfg or load_config("llm")
        self.dataset = dataset
        self.model = model or self.cfg["model"]
        self.max_tokens = int(max_tokens or self.cfg["max_tokens"])
        self.invalid_retries = int(self.cfg.get("invalid_retries", 0))
        # json_schema (grammar-constrained decoding) or json_object (any JSON; the schema is checked here, in parse_json)
        self.response_format = response_format or self.cfg.get("response_format", "json_schema")
        if self.response_format not in {"json_schema", "json_object"}:
            raise ValueError(f"response_format must be json_schema or json_object, got {self.response_format}")
        # what changes the answers besides the prompt and the sampling params: part of the cache key
        self.backend = {"server": "llama.cpp", "gguf": model_file(self.cfg, self.model).name,
                        "kv_cache": str((self.cfg.get("server") or {}).get("cache_type", "f16"))}
        self.mock = mock_mode()
        if self.mock:
            self.model = "mock/" + self.model
        self.server_checked = False        # checked before the first cache miss: pure cache reads need no server
        self.cache = LLMCache(cache_path(dataset))
        self.session_seconds = 0.0          # summed request latency of the new calls (GPU time x slots in use)
        self.calls = 0
        self.failures = 0

    def params(self, extra: dict | None = None) -> dict:
        params = {"temperature": self.cfg["temperature"], "seed": self.cfg["seed"], "max_tokens": self.max_tokens,
                  "thinking": bool(self.cfg.get("thinking", False))}
        if self.response_format != "json_schema":          # in the cache key only when not the default
            params["response_format"] = self.response_format
        params.update(extra or {})
        return params

    def key(self, prompt_hash: str, messages: list[dict], params: dict) -> str:
        return cache_key(self.model, self.backend, prompt_hash, messages, params)

    async def complete(self, http: httpx.AsyncClient | None, semaphore: asyncio.Semaphore, *, record_id: str, stage: str,
                       prompt_hash: str, messages: list[dict], schema: dict, extra_params: dict | None = None,
                       mock_hint: dict | None = None) -> dict:
        params = self.params(extra_params)
        key = self.key(prompt_hash, messages, params)
        cached = self.cache.get(key)
        if cached is not None:
            # identical prompts (e.g. two windowed long functions) share one cached call: relabel for this record
            return {**cached, "id": record_id, "stage": stage}
        if not self.mock and not self.server_checked:
            check_server(self.cfg, self.model)           # sync and short: no other request runs meanwhile
            self.server_checked = True
        async with semaphore:
            started = time.perf_counter()
            # invalid answer (bad JSON, or finish_reason=length: a runaway answer cut at max_tokens) -> ask again with
            # seed+1, +2 ... (llm.yaml invalid_retries). The cache key stays the one of the original params.
            attempt, usage = 0, {"prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0}
            while True:
                request_params = params if attempt == 0 else {**params, "seed": int(params["seed"]) + attempt}
                if self.mock:
                    response = _mock_response(stage, messages, mock_hint or {})
                else:
                    response = await self._request(http, messages, schema, request_params)
                if response is None:
                    break
                for name in usage:
                    usage[name] += int((response.get("usage") or {}).get(name) or 0)
                parsed, error = parse_json(response.get("content"), schema)
                if error == "repaired" and response.get("finish_reason") == "length":
                    parsed, error = None, "truncated at max_tokens"     # cut off: closing it would accept half an answer
                if parsed is not None or attempt >= self.invalid_retries:
                    break
                log.info("[%s] %s %s: invalid answer (finish=%s, %s) - retry %d/%d with seed %d", self.dataset,
                         record_id, stage, response.get("finish_reason"), error, attempt + 1, self.invalid_retries,
                         int(params["seed"]) + attempt + 1)
                attempt += 1
            latency = time.perf_counter() - started
        self.session_seconds += latency
        if response is None:
            self.failures += 1
            return {"key": key, "id": record_id, "stage": stage, "status": "error", "parsed": None}
        content = response.get("content")
        entry = {
            "key": key, "dataset": self.dataset, "id": record_id, "stage": stage, "model": self.model,
            "provider": response.get("provider"), "params": params, "prompt_hash": prompt_hash,
            "content": content, "finish_reason": response.get("finish_reason"), "usage": usage,
            "cost_usd": 0.0, "latency_s": round(latency, 3),
            "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
            "status": "ok" if parsed is not None else "invalid_json", "parse_error": error, "parsed": parsed,
            "attempts": attempt + 1, "seed_used": int(request_params["seed"]), "repaired": error == "repaired",
        }
        self.cache.put(entry)
        self.calls += 1
        return entry

    async def _request(self, http: httpx.AsyncClient, messages: list[dict], schema: dict, params: dict) -> dict | None:
        body = {
            "model": self.model, "messages": messages,
            "temperature": params["temperature"], "seed": params["seed"], "max_tokens": params["max_tokens"],
            "chat_template_kwargs": {"enable_thinking": bool(params.get("thinking", False))},
            "response_format": ({"type": "json_schema", "json_schema": {"name": "answer", "strict": True, "schema": schema}}
                                if self.response_format == "json_schema" else {"type": "json_object"}),
        }
        # params["repeat"] (P4 step 7) only changes the cache key; the request itself is identical
        url = self.cfg["base_url"].rstrip("/") + "/chat/completions"
        retries = int(self.cfg.get("max_retries", 3))
        down = False
        for attempt in range(retries + 1):
            try:
                reply = await http.post(url, json=body, timeout=float(self.cfg.get("timeout_s", 900)))
                down = False
                if reply.status_code == 200:
                    payload = reply.json()
                    if "error" in payload:
                        raise httpx.HTTPStatusError(str(payload["error"])[:200], request=reply.request, response=reply)
                    choice = (payload.get("choices") or [{}])[0]
                    usage = payload.get("usage") or {}
                    details = usage.get("completion_tokens_details") or {}
                    return {
                        "content": (choice.get("message") or {}).get("content"),
                        "finish_reason": choice.get("finish_reason"),
                        "provider": f"llama.cpp/{self.backend['gguf']}",
                        "usage": {"prompt_tokens": usage.get("prompt_tokens", 0),
                                  "completion_tokens": usage.get("completion_tokens", 0),
                                  "reasoning_tokens": details.get("reasoning_tokens", 0)},
                    }
                if 400 <= reply.status_code < 500:
                    # e.g. a prompt longer than the server context (llm.yaml server.ctx_size): retrying cannot help
                    log.info("non-retryable HTTP %d: %s", reply.status_code, reply.text[:300])
                    return None
                log.info("HTTP %d (attempt %d): %s", reply.status_code, attempt + 1, reply.text[:160])
            except (httpx.ConnectError, httpx.RemoteProtocolError) as exc:
                down = True
                log.info("server not reachable (attempt %d): %s", attempt + 1, str(exc)[:160])
            except Exception as exc:  # noqa: BLE001 - timeouts, server errors
                log.info("request error (attempt %d): %s", attempt + 1, str(exc)[:160])
            await asyncio.sleep(min(30.0, 2 ** attempt + random.random()))
        if down:
            raise LLMServerError(f"LLM server at {server_root(self.cfg)} went away - restart it "
                                 f"({server_hint(self.cfg, self.model.removeprefix('mock/'))}) and re-run: finished "
                                 f"calls are cached")
        return None


# ---------------------------------------------------------------- mock LLM (offline smoke tests)
def _mock_response(stage: str, messages: list[dict], hint: dict) -> dict:
    text = messages[-1]["content"]
    digest = int(hashlib.md5(text.encode()).hexdigest()[:8], 16)
    rng = random.Random(digest)
    if stage.endswith("pass1"):
        sinks = hint.get("sinks") or []
        hyps = []
        for sink in sinks[: rng.randint(0, 3)]:
            var = (sink.get("vars") or ["len"])[0]
            hyps.append({"cwe": rng.choice(["CWE-787", "CWE-125", "CWE-476", "CWE-190"]), "sink_line": int(sink["line"]),
                         "variable": var, "required_guard": f"{var} is within bounds", "rationale": "mock hypothesis"})
        content = json.dumps({"hypotheses": hyps})
    elif "zeroshot" in stage:
        content = json.dumps({"verdict": rng.choice(["vulnerable", "not_vulnerable"]), "evidence_lines": [1],
                              "confidence": round(rng.random(), 3)})
    else:
        guard = hint.get("guard_candidates") or []
        vulnerable = rng.random() < 0.5
        content = json.dumps({"verdict": "vulnerable" if vulnerable else "not_vulnerable",
                              "evidence_lines": [int(hint.get("sink_line") or 1)], "sink": str(hint.get("sink") or "?"),
                              "guard_line": None if vulnerable or not guard else int(rng.choice(guard)),
                              "confidence": round(rng.random(), 3)})
    usage = {"prompt_tokens": len(text) // 4 + 80, "completion_tokens": 120, "reasoning_tokens": 0}
    return {"content": content, "finish_reason": "stop", "provider": "mock", "usage": usage}


async def run_requests(client: LLMClient, jobs: list[dict], concurrency: int | None = None, progress_every: int = 100) -> list[dict]:
    """jobs: dicts with record_id, stage, prompt_hash, messages, schema, extra_params, mock_hint.
    concurrency should equal the server slots (llm.yaml concurrency = server.slots): more requests only queue."""
    semaphore = asyncio.Semaphore(int(concurrency or client.cfg.get("concurrency", 4)))
    limits = httpx.Limits(max_connections=16, max_keepalive_connections=16)
    results: list[dict | None] = [None] * len(jobs)
    started = time.perf_counter()
    done = 0
    async with httpx.AsyncClient(limits=limits, http2=False) as http:
        async def one(index: int, job: dict) -> None:
            nonlocal done
            results[index] = await client.complete(http, semaphore, **job)
            done += 1
            if progress_every and done % progress_every == 0:
                elapsed = max(time.perf_counter() - started, 1e-6)
                log.info("[%s] %d/%d calls | new=%d failures=%d | %.2f calls/s | ETA %.1f h", client.dataset, done,
                         len(jobs), client.calls, client.failures, done / elapsed,
                         (len(jobs) - done) * elapsed / done / 3600)
        tasks = [asyncio.create_task(one(i, job)) for i, job in enumerate(jobs)]
        try:
            await asyncio.gather(*tasks)
        except LLMServerError:
            for task in tasks:
                task.cancel()
            raise
    return [r for r in results if r is not None]
