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


def test_bonus_confidence_threshold_before_after(tmp_path: Path) -> None:
    """B1: low-confidence hedges are rejected; explicit facts pass the threshold."""

    from memory_store import score_fact_confidence

    low_msg = "Hình như mình đang sống ở Hà Nội."
    high_msg = "Mình đang sống ở Huế."
    assert score_fact_confidence("location", "Hà Nội", low_msg) < 0.7
    assert score_fact_confidence("location", "Huế", high_msg) >= 0.7

    config = replace(make_config(tmp_path), confidence_threshold=0.7)
    agent = AdvancedAgent(config, force_offline=True, enable_decay=False)
    agent.reply("u", "t1", low_msg)
    profile_after_low = agent.profile_store.read_text("u")
    assert "Hà Nội" not in profile_after_low and "hà nội" not in _norm(profile_after_low)

    agent.reply("u", "t1", high_msg)
    profile_after_high = agent.profile_store.read_text("u")
    assert "Huế" in profile_after_high
    answer = _norm(agent.reply("u", "fresh", "Mình đang ở đâu?")["response"])
    assert "huế" in answer and "hà nội" not in answer


def test_bonus_memory_decay_ttl(tmp_path: Path) -> None:
    """B2: unused facts expire after decay_ttl_turns without reinforcement."""

    config = make_config(tmp_path)
    agent = AdvancedAgent(config, force_offline=True, enable_decay=True, decay_ttl_turns=3)
    agent.reply("u", "learn", "Mình tên là Lan Anh.")
    assert "Lan Anh" in agent.profile_store.read_text("u")

    for idx in range(4):
        agent.reply("u", f"idle-{idx}", "Ok, tiếp tục nhé.")

    profile = agent.profile_store.read_text("u")
    assert "Lan Anh" not in profile
    answer = _norm(agent.reply("u", "ask", "Mình tên gì?")["response"])
    assert "lan anh" not in answer


def test_bonus_live_wiring_force_offline(tmp_path: Path) -> None:
    """B3: force_offline never builds live agent; live wiring uses provider config."""

    config = make_config(tmp_path)
    offline_agent = AdvancedAgent(config, force_offline=True)
    assert offline_agent.langchain_agent is None
    result = offline_agent.reply("u", "t", "Xin chào")
    assert result["mode"] == "offline"

    class FakeModel:
        def invoke(self, prompt: str):
            assert "Hồ sơ bền vững" in prompt or "History" in prompt or "User:" in prompt
            return type("Msg", (), {"content": "Live fake trả lời Huế."})()

    live_agent = AdvancedAgent(config, force_offline=True)
    live_agent.force_offline = False
    live_agent.langchain_agent = {
        "model": FakeModel(),
        "provider": "openai",
        "model_name": "fake-model",
    }
    live_agent.reply("u", "learn", "Mình đang sống ở Huế.")
    live = live_agent.reply("u", "ask", "Mình đang ở đâu?")
    assert live["mode"] == "live"
    assert "huế" in _norm(live["response"])
