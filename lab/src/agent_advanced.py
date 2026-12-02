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
)
from model_provider import build_chat_model

_FACT_LINE_RE = re.compile(r"^-\s*([a-z_]+)\s*:\s*(.+?)\s*$", re.IGNORECASE | re.MULTILINE)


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


def _parse_profile(text: str) -> dict[str, str]:
    facts: dict[str, str] = {}
    for match in _FACT_LINE_RE.finditer(text or ""):
        key = match.group(1).strip().lower()
        value = match.group(2).strip()
        if key and value:
            facts[key] = value
    return facts


def _format_profile(facts: dict[str, str]) -> str:
    lines = ["# User Profile"]
    for key in PROFILE_FIELDS:
        if key in facts and facts[key]:
            lines.append(f"- {key}: {facts[key]}")
    for key, value in facts.items():
        if key not in PROFILE_FIELDS and value:
            lines.append(f"- {key}: {value}")
    return "\n".join(lines) + "\n"


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Agent B: persistent User.md + compact thread memory."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        if self.langchain_agent is not None and not self.force_offline:
            raise NotImplementedError("live advanced path is bonus-only")
        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return int(self.thread_tokens.get(thread_id, 0))

    def prompt_token_usage(self, thread_id: str) -> int:
        return int(self.thread_prompt_tokens.get(thread_id, 0))

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        return self.compact_memory.compaction_count(thread_id)

    def _load_facts(self, user_id: str) -> dict[str, str]:
        return _parse_profile(self.profile_store.read_text(user_id))

    def _save_facts(self, user_id: str, facts: dict[str, str]) -> None:
        self.profile_store.write_text(user_id, _format_profile(facts))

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

        # Broad recall questions: include all known current facts once.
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
            facts = self._load_facts(user_id)
            facts.update(updates)
            self._save_facts(user_id, facts)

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

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — bỏ qua được nếu chỉ làm offline.

        Wire a live agent with tools and compact middleware.

        High-level design:
        - `build_chat_model(self.config.model)` for the selected provider
        - `InMemorySaver` for short-term thread state
        - tool to read `User.md`
        - tool to write/edit `User.md`
        - dynamic prompt that injects profile memory
        - summarization middleware for long threads
        """

        raise NotImplementedError
