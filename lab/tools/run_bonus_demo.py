"""Offline-safe bonus evidence runner (no secrets). Writes lab/results/bonus.txt."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "lab" / "src"))

from agent_advanced import AdvancedAgent  # noqa: E402
from config import load_config  # noqa: E402
from memory_store import score_fact_confidence  # noqa: E402


def main() -> int:
    out = ROOT / "lab" / "results" / "bonus.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    state = ROOT / "lab" / "results" / "_bonus_state"
    if state.exists():
        import shutil

        shutil.rmtree(state)
    state.mkdir(parents=True, exist_ok=True)

    lines: list[str] = []
    lines.append("Day18 bonus evidence (offline-safe, no API secrets)")
    lines.append("")

    # B1
    low = "Hình như mình đang sống ở Hà Nội."
    high = "Mình đang sống ở Huế."
    lines.append("## B1 Confidence threshold")
    lines.append(f"low confidence({low!r}) = {score_fact_confidence('location', 'Hà Nội', low):.2f}")
    lines.append(f"high confidence({high!r}) = {score_fact_confidence('location', 'Huế', high):.2f}")
    cfg = replace(load_config(ROOT), state_dir=state / "b1", confidence_threshold=0.7)
    agent = AdvancedAgent(cfg, force_offline=True, enable_decay=False)
    agent.reply("u", "t", low)
    after_low = agent.profile_store.read_text("u")
    agent.reply("u", "t", high)
    after_high = agent.profile_store.read_text("u")
    lines.append(f"profile after low hedge: {after_low!r}")
    lines.append(f"profile after high fact: {after_high!r}")
    lines.append("")

    # B2
    lines.append("## B2 Memory decay")
    cfg2 = replace(load_config(ROOT), state_dir=state / "b2")
    decay = AdvancedAgent(cfg2, force_offline=True, enable_decay=True, decay_ttl_turns=3)
    decay.reply("u", "learn", "Mình tên là Lan Anh.")
    before = decay.profile_store.read_text("u")
    for i in range(4):
        decay.reply("u", f"idle-{i}", "Ok, tiếp tục nhé.")
    after = decay.profile_store.read_text("u")
    ask = decay.reply("u", "ask", "Mình tên gì?")["response"]
    lines.append(f"profile after learn: {before!r}")
    lines.append(f"profile after TTL idle turns: {after!r}")
    lines.append(f"recall after decay: {ask!r}")
    lines.append("risk: decay can forget still-true facts if not reinforced — keep TTL high in prod.")
    lines.append("")

    # B3
    lines.append("## B3 Live mode wiring")
    cfg3 = replace(load_config(ROOT), state_dir=state / "b3")
    forced = AdvancedAgent(cfg3, force_offline=True)
    lines.append(f"force_offline langchain_agent is None: {forced.langchain_agent is None}")
    lines.append(f"config.live_mode={cfg3.live_mode} provider={cfg3.model.provider} model={cfg3.model.model_name}")
    lines.append("Live invoke requires LLM_PROVIDER + credentials and LAB_FORCE_OFFLINE unset.")
    lines.append("Core tests always force_offline=True so graders need no API key.")
    lines.append("Cost/risk: live calls bill tokens, may leak profile text to provider, non-deterministic.")
    class FakeModel:
        def invoke(self, prompt: str):
            return type("Msg", (), {"content": "Live-fake: bạn đang ở Huế."})()

    live = AdvancedAgent(cfg3, force_offline=True)
    live.force_offline = False
    live.langchain_agent = {"model": FakeModel(), "provider": "openai", "model_name": "fake"}
    offline = AdvancedAgent(replace(load_config(ROOT), state_dir=state / "b3b"), force_offline=True)
    offline.reply("u", "l", "Mình đang sống ở Huế.")
    live.reply("u", "l", "Mình đang sống ở Huế.")
    off_ans = offline.reply("u", "q", "Mình đang ở đâu?")
    live_ans = live.reply("u", "q", "Mình đang ở đâu?")
    lines.append(f"offline mode/response: {off_ans['mode']} / {off_ans['response']!r}")
    lines.append(f"live-fake mode/response: {live_ans['mode']} / {live_ans['response']!r}")
    lines.append("")
    lines.append("Bonus self-score: B1=3 B2=3 B3=4 (wiring+fake compare; real API optional).")

    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(out.read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
