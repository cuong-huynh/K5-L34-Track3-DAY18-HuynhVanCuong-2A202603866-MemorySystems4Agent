from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    PROFILE_FIELDS,
    CompactMemoryManager,
    UserProfileStore,
    estimate_tokens,
    extract_profile_updates,
    score_fact_confidence,
)
from model_provider import build_chat_model, message_text

_FACT_LINE_RE = re.compile(
    r"^-\s*([a-z_]+)\s*:\s*(.+?)(?:\s*#\s*touch=(\d+);\s*hits=(\d+))?\s*$",
    re.IGNORECASE | re.MULTILINE,
)
_CLOCK_RE = re.compile(r"^#\s*clock:\s*(\d+)\s*$", re.IGNORECASE | re.MULTILINE)


def _nfc_casefold(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def _is_question(message: str) -> bool:
    text = (message or "").strip()
    if text.endswith("?"):
        return True
    low = _nfc_casefold(text)
    return any(
        marker in low
        for marker in (
            "tên gì",
            "ở đâu",
            "làm nghề gì",
            "nghề gì",
            "phải không",
            "là gì",
            "nhắc lại",
        )
    )


@dataclass
class FactMeta:
    value: str
    touch: int = 0
    hits: int = 1


def _parse_profile_rich(text: str) -> tuple[int, dict[str, FactMeta]]:
    clock_match = _CLOCK_RE.search(text or "")
    clock = int(clock_match.group(1)) if clock_match else 0
    facts: dict[str, FactMeta] = {}
    for match in _FACT_LINE_RE.finditer(text or ""):
        key = match.group(1).strip().lower()
        value = match.group(2).strip()
        if not key or not value:
            continue
        touch = int(match.group(3)) if match.group(3) else clock
        hits = int(match.group(4)) if match.group(4) else 1
        facts[key] = FactMeta(value=value, touch=touch, hits=hits)
    return clock, facts


def _format_profile_rich(clock: int, facts: dict[str, FactMeta]) -> str:
    lines = ["# User Profile", f"# clock: {clock}"]
    ordered = list(PROFILE_FIELDS.keys()) + [k for k in facts if k not in PROFILE_FIELDS]
    for key in ordered:
        meta = facts.get(key)
        if not meta or not meta.value:
            continue
        lines.append(f"- {key}: {meta.value} # touch={meta.touch};hits={meta.hits}")
    return "\n".join(lines) + "\n"


def _parse_profile(text: str) -> dict[str, str]:
    _, rich = _parse_profile_rich(text)
    return {key: meta.value for key, meta in rich.items()}


def _format_profile(facts: dict[str, str]) -> str:
    rich = {key: FactMeta(value=value, touch=0, hits=1) for key, value in facts.items() if value}
    return _format_profile_rich(0, rich)


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Agent B: persistent User.md + compact thread memory (+ bonus confidence/decay/live)."""

    def __init__(
        self,
        config: LabConfig | None = None,
        force_offline: bool = False,
        *,
        decay_ttl_turns: int = 5,
        enable_decay: bool = False,
    ) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.decay_ttl_turns = max(1, int(decay_ttl_turns))
        self.enable_decay = enable_decay
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        self.langchain_agent = None
        if not force_offline and self.config.live_mode:
            try:
                self.langchain_agent = self._maybe_build_langchain_agent()
            except Exception:
                self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        if self.langchain_agent is not None and not self.force_offline:
            return self._reply_live(user_id, thread_id, message)
        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return int(self.thread_tokens.get(thread_id, 0))

    def prompt_token_usage(self, thread_id: str) -> int:
        return int(self.thread_prompt_tokens.get(thread_id, 0))

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        return self.compact_memory.compaction_count(thread_id)

    def _raw_profile(self, user_id: str) -> str:
        return self.profile_store.read_text(user_id)

    def _is_managed_profile(self, text: str) -> bool:
        # Opaque preseeded profiles (prompt tests) must not be rewritten into structured form.
        if not (text or "").strip():
            return True
        return bool(_CLOCK_RE.search(text) or _FACT_LINE_RE.search(text))

    def _load_rich(self, user_id: str) -> tuple[int, dict[str, FactMeta]]:
        return _parse_profile_rich(self._raw_profile(user_id))

    def _save_rich(self, user_id: str, clock: int, facts: dict[str, FactMeta]) -> None:
        self.profile_store.write_text(user_id, _format_profile_rich(clock, facts))

    def _load_facts(self, user_id: str) -> dict[str, str]:
        raw = self._raw_profile(user_id)
        if raw.strip() and not self._is_managed_profile(raw):
            return {}
        clock, rich = _parse_profile_rich(raw)
        active = self._decay_facts(clock, rich)
        if self.enable_decay and active != rich:
            self._save_rich(user_id, clock, active)
        return {key: meta.value for key, meta in active.items()}

    def _decay_facts(self, clock: int, facts: dict[str, FactMeta]) -> dict[str, FactMeta]:
        if not self.enable_decay:
            return dict(facts)
        kept: dict[str, FactMeta] = {}
        for key, meta in facts.items():
            age = clock - int(meta.touch)
            if age <= self.decay_ttl_turns:
                kept[key] = meta
        return kept

    def _save_facts(self, user_id: str, facts: dict[str, str]) -> None:
        clock, _ = self._load_rich(user_id)
        rich = {key: FactMeta(value=value, touch=clock, hits=1) for key, value in facts.items() if value}
        self._save_rich(user_id, clock, rich)

    def _persist_confident_updates(self, user_id: str, message: str) -> dict[str, float]:
        """Apply extract + B1 confidence filter + refresh touch for written facts."""

        updates = extract_profile_updates(message)
        raw = self._raw_profile(user_id)
        if raw.strip() and not self._is_managed_profile(raw):
            # First structured write replaces opaque seed intentionally.
            clock, rich = 0, {}
        else:
            clock, rich = _parse_profile_rich(raw)
        clock += 1
        rich = self._decay_facts(clock, rich)
        accepted: dict[str, float] = {}
        threshold = float(self.config.confidence_threshold)
        for key, value in updates.items():
            confidence = score_fact_confidence(key, value, message)
            if confidence < threshold:
                continue
            previous = rich.get(key)
            hits = (previous.hits + 1) if previous and previous.value == value else 1
            rich[key] = FactMeta(value=value, touch=clock, hits=hits)
            accepted[key] = confidence
        self._save_rich(user_id, clock, rich)
        return accepted

    def _bump_clock_only(self, user_id: str) -> None:
        raw = self._raw_profile(user_id)
        if raw.strip() and not self._is_managed_profile(raw):
            return
        clock, rich = _parse_profile_rich(raw)
        clock += 1
        rich = self._decay_facts(clock, rich)
        self._save_rich(user_id, clock, rich)

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        profile = self.profile_store.read_text(user_id)
        ctx = self.compact_memory.context(thread_id)
        total = estimate_tokens(profile)
        total += estimate_tokens(str(ctx.get("summary") or ""))
        for message in ctx.get("messages") or []:
            if isinstance(message, dict):
                total += estimate_tokens(str(message.get("content") or ""))
        return total

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        _ = thread_id
        facts = self._load_facts(user_id)
        if not _is_question(message):
            return "Đã ghi nhận."

        low = _nfc_casefold(message)
        parts: list[str] = []

        ask_name = any(k in low for k in ("tên", "tôi là ai", "mình là ai"))
        ask_location = any(k in low for k in ("ở đâu", "nơi", "đang ở", "sống", "đang ở đâu"))
        ask_profession = any(k in low for k in ("nghề", "làm gì", "công việc", "làm nghề"))
        ask_style = any(k in low for k in ("style", "phong cách", "trả lời"))
        ask_drink = "uống" in low or "đồ uống" in low
        ask_food = "món" in low or "ăn" in low
        ask_pet = "thú cưng" in low or "corgi" in low or "pet" in low
        ask_generic = "là gì" in low or "nhắc lại" in low or "hiện tại" in low

        if ask_name and facts.get("name"):
            parts.append(f"Tên của bạn là {facts['name']}.")
        if ask_location and facts.get("location"):
            parts.append(f"Bạn đang sống ở {facts['location']}.")
        if ask_profession and facts.get("profession"):
            parts.append(f"Bạn làm {facts['profession']}.")
        if ask_style and facts.get("response_style"):
            parts.append(f"Style trả lời bạn thích là {facts['response_style']}.")
        if ask_drink and facts.get("favorite_drink"):
            parts.append(f"Bạn thích uống {facts['favorite_drink']}.")
        if ask_food and facts.get("favorite_food"):
            parts.append(f"Bạn thích ăn {facts['favorite_food']}.")
        if ask_pet and facts.get("pet"):
            parts.append(f"Thú cưng của bạn là {facts['pet']}.")

        if ask_generic and not parts:
            if facts.get("name"):
                parts.append(f"Tên của bạn là {facts['name']}.")
            if facts.get("location"):
                parts.append(f"Bạn đang sống ở {facts['location']}.")
            if facts.get("profession"):
                parts.append(f"Bạn làm {facts['profession']}.")
            if facts.get("response_style"):
                parts.append(f"Style trả lời bạn thích là {facts['response_style']}.")
            if facts.get("favorite_drink"):
                parts.append(f"Bạn thích uống {facts['favorite_drink']}.")
            if facts.get("favorite_food"):
                parts.append(f"Bạn thích ăn {facts['favorite_food']}.")
            if facts.get("pet"):
                parts.append(f"Thú cưng của bạn là {facts['pet']}.")

        if not parts and facts:
            for key, value in facts.items():
                label = PROFILE_FIELDS.get(key, key)
                parts.append(f"{label}: {value}.")

        if not parts:
            return "Mình chưa có thông tin đó trong hồ sơ."
        return " ".join(parts)

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        updates = extract_profile_updates(message)
        if updates:
            self._persist_confident_updates(user_id, message)
        else:
            # Still advance clock so decay is measurable across turns.
            self._bump_clock_only(user_id)

        self.compact_memory.append(thread_id, "user", message)
        prompt_turn = self._estimate_prompt_context_tokens(user_id, thread_id)

        response_text = self._offline_response(user_id, thread_id, message)
        self.compact_memory.append(thread_id, "assistant", response_text)

        self.thread_tokens[thread_id] = self.token_usage(thread_id) + estimate_tokens(message) + estimate_tokens(
            response_text
        )
        self.thread_prompt_tokens[thread_id] = self.prompt_token_usage(thread_id) + prompt_turn

        return {
            "response": response_text,
            "prompt_tokens": prompt_turn,
            "mode": "offline",
        }

    def _reply_live(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Live path: persist offline-style memory, then ask the configured chat model."""

        if extract_profile_updates(message):
            self._persist_confident_updates(user_id, message)
        else:
            self._bump_clock_only(user_id)

        self.compact_memory.append(thread_id, "user", message)
        prompt_turn = self._estimate_prompt_context_tokens(user_id, thread_id)
        profile = self.profile_store.read_text(user_id)
        ctx = self.compact_memory.context(thread_id)
        recent = ctx.get("messages") or []
        summary = str(ctx.get("summary") or "")
        history = "\n".join(
            f"{m.get('role', 'user')}: {m.get('content', '')}" for m in recent if isinstance(m, dict)
        )
        prompt = (
            "Bạn là trợ lý nhớ hồ sơ người dùng. Trả lời ngắn bằng tiếng Việt.\n"
            f"Hồ sơ bền vững:\n{profile}\n"
            f"Summary thread:\n{summary}\n"
            f"Recent:\n{history}\n"
            f"Câu hỏi/tin nhắn hiện tại: {message}"
        )
        try:
            model = self.langchain_agent["model"]
            raw = model.invoke(prompt)
            response_text = message_text(raw).strip() or "Đã ghi nhận."
        except Exception as exc:  # noqa: BLE001 — fall back so core never hard-depends on live
            response_text = self._offline_response(user_id, thread_id, message)
            response_text = f"{response_text} (live fallback: {type(exc).__name__})"

        self.compact_memory.append(thread_id, "assistant", response_text)
        self.thread_tokens[thread_id] = self.token_usage(thread_id) + estimate_tokens(message) + estimate_tokens(
            response_text
        )
        self.thread_prompt_tokens[thread_id] = self.prompt_token_usage(thread_id) + prompt_turn
        return {
            "response": response_text,
            "prompt_tokens": prompt_turn,
            "mode": "live",
        }

    def _maybe_build_langchain_agent(self):
        """Bonus B3: wire provider chat model from LabConfig (lazy SDK import)."""

        model = build_chat_model(self.config.model)
        return {"model": model, "provider": self.config.model.provider, "model_name": self.config.model.model_name}
