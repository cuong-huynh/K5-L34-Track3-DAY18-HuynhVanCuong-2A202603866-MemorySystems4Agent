from __future__ import annotations

import unicodedata
from dataclasses import replace
from pathlib import Path

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import CompactMemoryManager, UserProfileStore


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def make_config(tmp_path: Path):
    """Build an isolated offline config with a low compact threshold."""

    cfg = load_config(tmp_path)
    return replace(
        cfg,
        state_dir=tmp_path / "state",
        compact_threshold_tokens=80,
        compact_keep_messages=2,
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """Verify User.md can be created, updated, and edited once."""

    store = UserProfileStore(tmp_path / "profiles")
    assert store.read_text("alice") == ""

    path = store.write_text("alice", "Huế và Huế")
    assert path == store.path_for("alice")
    assert store.read_text("alice") == "Huế và Huế"

    assert store.edit_text("alice", "Huế", "Đà Lạt") is True
    assert store.read_text("alice") == "Đà Lạt và Huế"
    assert store.edit_text("alice", "không tồn tại", "x") is False
    assert store.file_size("alice") == len("Đà Lạt và Huế".encode("utf-8"))

    store.write_text("bob", "Nha Trang")
    assert store.read_text("bob") == "Nha Trang"
    assert store.read_text("alice") == "Đà Lạt và Huế"


def test_compact_trigger(tmp_path: Path) -> None:
    """Verify long threads trigger compaction and keep recent messages."""

    _ = tmp_path
    manager = CompactMemoryManager(threshold_tokens=80, keep_messages=2)
    messages = [
        "Ghi chú alpha " * 30,
        "Ghi chú beta " * 30,
        "gần nhất một",
        "gần nhất hai",
    ]
    for text in messages:
        manager.append("thread", "user", text)

    ctx = manager.context("thread")
    assert isinstance(ctx["summary"], str) and ctx["summary"].strip()
    assert ctx["messages"][-2:] == [{"role": "user", "content": text} for text in messages[-2:]]
    assert manager.compaction_count("thread") > 0
    assert ctx["compactions"] == manager.compaction_count("thread")


def test_cross_session_recall(tmp_path: Path) -> None:
    """Verify advanced remembers across sessions and baseline does not."""

    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)

    baseline.reply("person", "old", "Mình tên là Lan Anh.")
    advanced.reply("person", "old", "Mình tên là Lan Anh. Mình đang sống ở Nha Trang.")

    baseline_new = _norm(baseline.reply("person", "new", "Mình tên gì?")["response"])
    assert "lan anh" not in baseline_new
    assert baseline.memory_file_size("person") == 0

    restarted = AdvancedAgent(config, force_offline=True)
    advanced_new = _norm(
        restarted.reply("person", "fresh", "Tên mình và nơi mình đang sống là gì?")["response"]
    )
    assert "lan anh" in advanced_new and "nha trang" in advanced_new
    assert restarted.memory_file_size("person") > 0


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """Compare prompt load of baseline vs advanced on a long thread."""

    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)

    for idx in range(36):
        text = ("Tin tức kỹ thuật và bối cảnh dài về một hệ thống phần mềm. " * 10) + str(idx)
        baseline.reply("reader", "long", text)
        advanced.reply("reader", "long", text)

    assert advanced.compaction_count("long") > 0
    assert 0 < advanced.prompt_token_usage("long") < baseline.prompt_token_usage("long")
