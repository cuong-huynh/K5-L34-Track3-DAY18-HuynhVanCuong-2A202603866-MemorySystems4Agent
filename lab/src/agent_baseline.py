from __future__ import annotations

import unicodedata
from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import estimate_tokens, extract_profile_updates
from model_provider import build_chat_model


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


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
        )
    )


class BaselineAgent:
    """Agent A: within-thread memory only, no persistent User.md."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        # Required path is offline; live mode is bonus-only.
        _ = user_id
        if self.langchain_agent is not None and not self.force_offline:
            raise NotImplementedError("live baseline path is bonus-only")
        return self._reply_offline(thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return 0 if session is None else session.token_usage

    def prompt_token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return 0 if session is None else session.prompt_tokens_processed

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        return 0

    def _facts_from_history(self, messages: list[dict[str, str]]) -> dict[str, str]:
        facts: dict[str, str] = {}
        for item in messages:
            if item.get("role") != "user":
                continue
            facts.update(extract_profile_updates(item.get("content") or ""))
        return facts

    def _offline_response(self, history: list[dict[str, str]], message: str) -> str:
        facts = self._facts_from_history(history)
        if not _is_question(message):
            return "Đã ghi nhận."

        low = _nfc_casefold(message)
        parts: list[str] = []
        if any(k in low for k in ("tên", "tôi là ai", "mình là ai")) and facts.get("name"):
            parts.append(f"Tên của bạn là {facts['name']}.")
        if any(k in low for k in ("ở đâu", "nơi ở", "đang ở", "sống")) and facts.get("location"):
            parts.append(f"Bạn đang ở {facts['location']}.")
        if any(k in low for k in ("nghề", "làm gì", "công việc")) and facts.get("profession"):
            parts.append(f"Bạn làm {facts['profession']}.")

        if not parts and facts:
            # Generic recall: dump known in-thread facts.
            for key, value in facts.items():
                parts.append(f"{key}: {value}")
        if not parts:
            return "Mình chưa nhớ thông tin đó trong hội thoại này."
        return " ".join(parts)

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        session = self.sessions.setdefault(thread_id, SessionState())

        prompt_turn = sum(estimate_tokens(m.get("content") or "") for m in session.messages)
        prompt_turn += estimate_tokens(message)

        # Facts come from history before this turn's question is treated as recall.
        history_before = list(session.messages)
        session.messages.append({"role": "user", "content": message})

        response_text = self._offline_response(history_before, message)
        session.messages.append({"role": "assistant", "content": response_text})

        session.token_usage += estimate_tokens(message) + estimate_tokens(response_text)
        session.prompt_tokens_processed += prompt_turn

        return {
            "response": response_text,
            "prompt_tokens": prompt_turn,
            "mode": "offline",
        }

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — bỏ qua được nếu chỉ làm offline.

        Optionally wire `create_agent` + `InMemorySaver` here.

        Use `build_chat_model(self.config.model)` so the baseline can run with any supported provider.
        """

        raise NotImplementedError
