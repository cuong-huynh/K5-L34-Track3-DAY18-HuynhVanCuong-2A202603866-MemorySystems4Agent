from __future__ import annotations

import json
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from tabulate import tabulate

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Read JSON conversations from disk."""

    return json.loads(path.read_text(encoding="utf-8"))


def recall_points(answer: str, expected: list[str]) -> float:
    """Return 0 / 0.5 / 1 depending on how many expected facts appear."""

    if not expected:
        return 0.0
    haystack = _norm(answer)
    hits = sum(1 for item in expected if _norm(item) in haystack)
    if hits == 0:
        return 0.0
    if hits == len(expected):
        return 1.0
    return 0.5


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Lightweight offline quality in [0, 5]: 5 * hit_ratio over expected facts."""

    if not expected or not (answer or "").strip():
        return 0.0
    haystack = _norm(answer)
    hits = sum(1 for item in expected if _norm(item) in haystack)
    score = 5.0 * (hits / len(expected))
    return max(0.0, min(5.0, score))


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Evaluate one agent: train turns then fresh-thread recalls; aggregate six metrics."""

    _ = config
    users = sorted({str(conv.get("user_id") or "") for conv in conversations if conv.get("user_id")})
    size_before = {user: int(agent.memory_file_size(user)) for user in users}

    threads: list[str] = []
    recall_scores: list[float] = []
    quality_scores: list[float] = []

    for conv in conversations:
        conv_id = str(conv.get("id") or "conv")
        user_id = str(conv.get("user_id") or "user")
        train_thread = f"{conv_id}-train"
        threads.append(train_thread)

        for turn in conv.get("turns") or []:
            agent.reply(user_id, train_thread, str(turn))

        for index, question in enumerate(conv.get("recall_questions") or []):
            recall_thread = f"{conv_id}-recall-{index}"
            threads.append(recall_thread)
            result = agent.reply(user_id, recall_thread, str(question.get("question") or ""))
            answer = str(result.get("response") or "")
            expected = list(question.get("expected_contains") or [])
            recall_scores.append(recall_points(answer, expected))
            quality_scores.append(heuristic_quality(answer, expected))

    agent_tokens_only = sum(int(agent.token_usage(thread_id)) for thread_id in threads)
    prompt_tokens_processed = sum(int(agent.prompt_token_usage(thread_id)) for thread_id in threads)
    compactions = sum(int(agent.compaction_count(thread_id)) for thread_id in threads)
    memory_growth_bytes = sum(int(agent.memory_file_size(user)) - size_before.get(user, 0) for user in users)

    if recall_scores:
        recall_score = sum(recall_scores) / len(recall_scores)
        response_quality = sum(quality_scores) / len(quality_scores)
    else:
        recall_score = 0.0
        response_quality = 0.0

    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=agent_tokens_only,
        prompt_tokens_processed=prompt_tokens_processed,
        recall_score=recall_score,
        response_quality=response_quality,
        memory_growth_bytes=memory_growth_bytes,
        compactions=compactions,
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Print a tabulated comparison with the required column labels."""

    headers = [
        "Agent",
        "Agent tokens only",
        "Prompt tokens processed",
        "Cross-session recall",
        "Response quality",
        "Memory growth (bytes)",
        "Compactions",
    ]
    table = [
        [
            row.agent_name,
            row.agent_tokens_only,
            row.prompt_tokens_processed,
            f"{row.recall_score:.3f}",
            f"{row.response_quality:.3f}",
            row.memory_growth_bytes,
            row.compactions,
        ]
        for row in rows
    ]
    return tabulate(table, headers=headers, tablefmt="github")


def main() -> None:
    """Run Standard and Long-Context Stress suites for Baseline vs Advanced."""

    root = Path(__file__).resolve().parents[2]
    base = load_config(root)
    suites = (
        ("Standard", root / "lab" / "raw-data" / "conversations.json"),
        ("Long-Context Stress", root / "lab" / "raw-data" / "advanced_long_context.json"),
    )

    for title, data_path in suites:
        conversations = load_conversations(data_path)
        rows: list[BenchmarkRow] = []
        for agent_name, factory in (
            ("Baseline", BaselineAgent),
            ("Advanced", AdvancedAgent),
        ):
            with TemporaryDirectory() as tmp:
                cfg = replace(base, state_dir=Path(tmp))
                agent = factory(cfg, force_offline=True)
                rows.append(run_agent_benchmark(agent_name, agent, conversations, cfg))
        print(title)
        print(format_rows(rows))
        print()


if __name__ == "__main__":
    main()
