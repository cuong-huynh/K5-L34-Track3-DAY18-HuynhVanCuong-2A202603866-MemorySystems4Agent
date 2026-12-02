from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from vi_text import find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}

_UNSAFE_USER = re.compile(r"[\\/:]|\.\.")
_SAFE_USER = re.compile(r"[^A-Za-z0-9._-]+")

_NAME_RE = re.compile(
    r"(?:mình\s+)?tên\s+là\s+([A-Za-zÀ-ỹ0-9][A-Za-zÀ-ỹ0-9 ]{0,48}?)(?=(?:\s+và\b|[.!,?]|$))",
    re.IGNORECASE,
)
_LIVE_AT_RE = re.compile(
    r"(?:đang\s+sống\s+ở|sống\s+ở|chuyển\s+sang\s+sống\s+ở|làm\s+việc\s+ở|đang\s+ở|ở)\s+",
    re.IGNORECASE,
)
_NEG_LOC_RE = re.compile(
    r"không\s+còn\s+(?:sống\s+)?ở\s+|không\s+sống\s+ở\s+|chứ\s+không\s+còn\s+ở\s+",
    re.IGNORECASE,
)
_PROF_STILL_RE = re.compile(
    r"(?:nghề(?:\s+của\s+mình)?\s+)?vẫn\s+là\s+([A-Za-zÀ-ỹ][A-Za-zÀ-ỹ0-9 /-]{1,48}?)(?=[.!,?]|$)",
    re.IGNORECASE,
)
_PROF_SWITCH_RE = re.compile(
    r"chuyển\s+sang\s+(?:làm\s+)?([A-Za-zÀ-ỹ][A-Za-zÀ-ỹ0-9 /-]{1,48}?)(?=[.!,?]|$)",
    re.IGNORECASE,
)
_PROF_DOING_RE = re.compile(
    r"(?:đang\s+làm|làm)\s+(?!việc\b)([A-Za-zÀ-ỹ][A-Za-zÀ-ỹ0-9 /-]{1,48}?)(?=[.!,?]|$)",
    re.IGNORECASE,
)
_STYLE_RE = re.compile(
    r"(?:trả\s+lời|style|phong\s+cách).{0,24}?(ngắn\s+gọn|3\s+bullet|ba\s+bullet)",
    re.IGNORECASE,
)
_DRINK_RE = re.compile(r"(cà\s+phê\s+sữa\s+đá|trà\s+đá|cà\s+phê)", re.IGNORECASE)
_FOOD_RE = re.compile(r"(mì\s+quảng|phở|bún\s+bò)", re.IGNORECASE)
_PET_RE = re.compile(r"(?:corgi|thú\s+cưng)\s*([A-Za-zÀ-ỹ0-9]*)", re.IGNORECASE)


def estimate_tokens(text: str) -> int:
    """Simple stable token estimator shared by both agents."""

    if text is None:
        return 0
    if not str(text).strip():
        return 0
    return max(1, len(str(text)) // 4)


def _nfc_casefold(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


@dataclass
class UserProfileStore:
    """Persistent storage for `User.md` under root_dir/<user>/User.md."""

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        raw = (user_id or "").strip()
        if not raw or _UNSAFE_USER.search(raw):
            raise ValueError(f"unsafe user id: {user_id!r}")
        safe = _SAFE_USER.sub("_", raw).strip("._")
        if not safe or safe in {".", ".."}:
            raise ValueError(f"unsafe user id: {user_id!r}")
        path = (self.root_dir / safe / "User.md").resolve()
        root = self.root_dir.resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"path escapes profile root: {user_id!r}")
        return path

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if not path.is_file():
            return ""
        return path.read_text(encoding="utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        current = self.read_text(user_id)
        if search_text not in current:
            return False
        updated = current.replace(search_text, replacement, 1)
        self.write_text(user_id, updated)
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        if not path.is_file():
            return 0
        return path.stat().st_size


def _is_question(sentence: str) -> bool:
    text = sentence.strip()
    if text.endswith("?"):
        return True
    low = _nfc_casefold(text)
    return "phải không" in low


def _is_meeting_noise(sentence: str) -> bool:
    low = _nfc_casefold(sentence)
    meeting_markers = ("họp", "không phải nơi ở", "không sống ở")
    soft = ("chỉ là nơi", "nơi đi họp", "bay ra họp", "nơi mình vừa")
    if any(m in low for m in meeting_markers) and (
        any(s in low for s in soft) or "không sống" in low or "không phải nơi ở" in low
    ):
        return True
    return False


def _strip_trailing_junk(value: str) -> str:
    return normalize_text(re.sub(r"[\s,;:]+$", "", value or ""))


def _location_from_sentence(sentence: str) -> str | None:
    if _is_meeting_noise(sentence):
        return None

    low = _nfc_casefold(sentence)
    locations = find_known_locations(sentence)
    if not locations:
        return None

    negated: set[str] = set()
    for match in _NEG_LOC_RE.finditer(sentence):
        tail = sentence[match.end() :]
        found = find_known_locations(tail[:48])
        if found:
            negated.add(found[0][0])

    # Prefer explicit residence / work phrasing.
    preferred: str | None = None
    for match in _LIVE_AT_RE.finditer(sentence):
        # Skip pure negation tails like "không còn ở Đà Nẵng".
        prefix = sentence[max(0, match.start() - 24) : match.start()]
        if _NEG_LOC_RE.search(prefix + match.group(0)):
            continue
        if re.search(r"không\s+còn\s+$", prefix, re.IGNORECASE):
            continue
        # "chứ không còn ở" already handled; avoid "ở" inside "không còn ở".
        window_start = max(0, match.start() - 16)
        if _nfc_casefold(sentence[window_start:match.end()]).find("không còn ở") >= 0:
            continue
        if _nfc_casefold(sentence[window_start:match.end()]).find("không sống ở") >= 0:
            continue
        tail = sentence[match.end() :]
        found = find_known_locations(tail[:64])
        if found and found[0][0] not in negated:
            preferred = found[0][0]
            break

    if preferred:
        return preferred

    # Fallback: last non-negated known location when sentence asserts residence.
    if any(k in low for k in ("sống ở", "đang ở", "làm việc ở", "chuyển sang")):
        for name, _ in reversed(locations):
            if name not in negated:
                return name
    return None


def _profession_from_sentence(sentence: str) -> str | None:
    low = _nfc_casefold(sentence)
    if "câu đùa" in low:
        match = _PROF_STILL_RE.search(sentence)
        if match:
            return _strip_trailing_junk(match.group(1))
        return None

    for pattern in (_PROF_STILL_RE, _PROF_SWITCH_RE, _PROF_DOING_RE):
        match = pattern.search(sentence)
        if not match:
            continue
        value = _strip_trailing_junk(match.group(1))
        # Avoid swallowing location clauses.
        if value.lower().startswith("việc"):
            continue
        if find_known_locations(value) and len(value.split()) <= 3 and "engineer" not in value.casefold():
            continue
        return value
    return None


def extract_profile_updates(message: str) -> dict[str, str]:
    """Convert raw user text into stable profile facts."""

    updates: dict[str, str] = {}
    for sentence in split_sentences(message):
        if not sentence or _is_question(sentence):
            continue

        name_match = _NAME_RE.search(sentence)
        if name_match:
            updates["name"] = _strip_trailing_junk(name_match.group(1))

        location = _location_from_sentence(sentence)
        if location:
            updates["location"] = location

        profession = _profession_from_sentence(sentence)
        if profession:
            updates["profession"] = profession

        style_match = _STYLE_RE.search(sentence)
        if style_match:
            updates["response_style"] = normalize_text(style_match.group(1))

        drink_match = _DRINK_RE.search(sentence)
        if drink_match and any(k in _nfc_casefold(sentence) for k in ("thích", "uống", "yêu thích")):
            updates["favorite_drink"] = normalize_text(drink_match.group(1))

        food_match = _FOOD_RE.search(sentence)
        if food_match and any(k in _nfc_casefold(sentence) for k in ("thích", "ăn", "yêu thích", "món")):
            updates["favorite_food"] = normalize_text(food_match.group(1))

        pet_match = _PET_RE.search(sentence)
        if pet_match and any(k in _nfc_casefold(sentence) for k in ("corgi", "thú cưng", "nuôi")):
            breed = "corgi" if "corgi" in _nfc_casefold(sentence) else "thú cưng"
            pet_name = _strip_trailing_junk(pet_match.group(1))
            updates["pet"] = f"{breed} {pet_name}".strip() if pet_name else breed

    return updates


def score_fact_confidence(field: str, value: str, message: str) -> float:
    """Bonus B1: estimate how confidently a fact should be written to User.md.

    Returns a score in [0, 1]. Explicit assertions score high; hedges score low.
    """

    _ = field
    _ = value
    low = _nfc_casefold(message)
    if any(h in low for h in ("hình như", "có lẽ", "không chắc", "maybe", "perhaps", "probably")):
        return 0.4
    if any(h in low for h in ("đùa", "giỡn", "chỉ là câu")):
        return 0.2
    if any(
        p in low
        for p in (
            "tên là",
            "đang sống ở",
            "sống ở",
            "làm việc ở",
            "đang làm",
            "vẫn là",
            "chuyển sang sống",
            "nghề",
        )
    ):
        return 0.95
    if " ở " in f" {low} " or low.startswith("ở "):
        return 0.75
    return 0.8


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Heuristic summary that keeps early stable facts when possible."""

    if not messages:
        return ""
    selected = list(messages[:max_items])
    if len(messages) > max_items:
        # Keep a little of the tail of the compacted batch too.
        tail = messages[-(min(2, len(messages) - max_items)) :]
        for item in tail:
            if item not in selected:
                selected.append(item)

    parts: list[str] = []
    for message in selected:
        role = message.get("role", "user")
        content = normalize_text(message.get("content", ""))
        if len(content) > 160:
            content = content[:160].rstrip() + "…"
        if content:
            parts.append(f"{role}: {content}")
    return " | ".join(parts)


@dataclass
class CompactMemoryManager:
    """Keep recent messages; fold older ones into a per-thread summary."""

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def _ensure(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            self.state[thread_id] = {
                "messages": [],
                "summary": "",
                "compactions": 0,
            }
        return self.state[thread_id]

    def _token_load(self, thread: dict[str, object]) -> int:
        summary = str(thread.get("summary") or "")
        messages = thread.get("messages") or []
        total = estimate_tokens(summary)
        for message in messages:
            if isinstance(message, dict):
                total += estimate_tokens(str(message.get("content") or ""))
        return total

    def _maybe_compact(self, thread: dict[str, object]) -> None:
        messages = thread["messages"]
        assert isinstance(messages, list)
        keep = max(0, int(self.keep_messages))
        if keep <= 0 or len(messages) <= keep:
            return
        if self._token_load(thread) <= self.threshold_tokens:
            return

        old = messages[:-keep]
        recent = messages[-keep:]
        if not old:
            return

        previous = str(thread.get("summary") or "").strip()
        chunk = summarize_messages(old)
        if previous and chunk:
            thread["summary"] = f"{previous}\n{chunk}"
        elif previous:
            thread["summary"] = previous
        else:
            thread["summary"] = chunk
        thread["messages"] = list(recent)
        thread["compactions"] = int(thread.get("compactions") or 0) + 1

    def append(self, thread_id: str, role: str, content: str) -> None:
        thread = self._ensure(thread_id)
        messages = thread["messages"]
        assert isinstance(messages, list)
        messages.append({"role": role, "content": content})
        self._maybe_compact(thread)

    def context(self, thread_id: str) -> dict[str, object]:
        thread = self._ensure(thread_id)
        messages = thread.get("messages") or []
        return {
            "messages": [dict(m) for m in messages if isinstance(m, dict)],
            "summary": str(thread.get("summary") or ""),
            "compactions": int(thread.get("compactions") or 0),
        }

    def compaction_count(self, thread_id: str) -> int:
        thread = self.state.get(thread_id)
        if not thread:
            return 0
        return int(thread.get("compactions") or 0)
