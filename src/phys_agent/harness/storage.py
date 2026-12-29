"""SQLite durable task & trajectory persistence for crash-resumable agent evaluation."""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any


class AgentSQLiteStore:
    """Normalized 3-table SQLite ledger (`runs`, `episodes`, `steps`).

    Persists every state-machine transition, tool call, deterministic verifier
    verdict, token count, and wall-clock latency immediately on commit so long
    GPU evaluations support crash-resume and post-hoc SQL analytics.
    """

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA foreign_keys=ON;")
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS runs (
                run_id TEXT PRIMARY KEY,
                model_id TEXT NOT NULL,
                created_at REAL NOT NULL,
                config_json TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS episodes (
                episode_id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL,
                task_id TEXT NOT NULL,
                domain TEXT NOT NULL,
                tier TEXT NOT NULL,
                arm TEXT NOT NULL,
                final_state TEXT NOT NULL,
                executable INTEGER NOT NULL,
                verifier_passed INTEGER NOT NULL,
                converged INTEGER NOT NULL,
                accuracy_passed INTEGER NOT NULL,
                predicted_value REAL,
                ground_truth REAL NOT NULL,
                abs_error REAL,
                rel_error REAL,
                n_tool_calls INTEGER NOT NULL,
                n_retries INTEGER NOT NULL,
                repaired_after_fail INTEGER NOT NULL,
                initial_violation_codes TEXT NOT NULL,
                final_violation_codes TEXT NOT NULL,
                prompt_tokens INTEGER NOT NULL,
                completion_tokens INTEGER NOT NULL,
                total_tokens INTEGER NOT NULL,
                elapsed_seconds REAL NOT NULL,
                created_at REAL NOT NULL,
                UNIQUE(run_id, task_id, arm),
                FOREIGN KEY(run_id) REFERENCES runs(run_id)
            );

            CREATE TABLE IF NOT EXISTS steps (
                step_id INTEGER PRIMARY KEY AUTOINCREMENT,
                episode_id INTEGER NOT NULL,
                step_idx INTEGER NOT NULL,
                state TEXT NOT NULL,
                tool_name TEXT,
                tool_args_json TEXT,
                tool_output_json TEXT,
                verifier_passed INTEGER,
                violation_codes_json TEXT,
                llm_raw_output TEXT,
                prompt_tokens INTEGER NOT NULL DEFAULT 0,
                completion_tokens INTEGER NOT NULL DEFAULT 0,
                latency_s REAL NOT NULL DEFAULT 0.0,
                FOREIGN KEY(episode_id) REFERENCES episodes(episode_id)
            );
            """
        )
        self.conn.commit()

    def register_run(self, run_id: str, model_id: str, config: dict[str, Any]) -> None:
        self.conn.execute(
            """
            INSERT OR REPLACE INTO runs (run_id, model_id, created_at, config_json)
            VALUES (?, ?, ?, ?)
            """,
            (run_id, model_id, time.time(), json.dumps(config, ensure_ascii=False)),
        )
        self.conn.commit()

    def has_episode(self, run_id: str, task_id: str, arm: str) -> bool:
        row = self.conn.execute(
            "SELECT 1 FROM episodes WHERE run_id = ? AND task_id = ? AND arm = ?",
            (run_id, task_id, arm),
        ).fetchone()
        return row is not None

    def save_episode(
        self,
        run_id: str,
        episode: dict[str, Any],
        steps: list[dict[str, Any]],
    ) -> int:
        cur = self.conn.cursor()
        cur.execute(
            """
            INSERT OR REPLACE INTO episodes (
                run_id, task_id, domain, tier, arm, final_state,
                executable, verifier_passed, converged, accuracy_passed,
                predicted_value, ground_truth, abs_error, rel_error,
                n_tool_calls, n_retries, repaired_after_fail,
                initial_violation_codes, final_violation_codes,
                prompt_tokens, completion_tokens, total_tokens,
                elapsed_seconds, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                episode["task_id"],
                episode["domain"],
                episode["tier"],
                episode["arm"],
                episode["final_state"],
                int(episode["executable"]),
                int(episode["verifier_passed"]),
                int(episode["converged"]),
                int(episode["accuracy_passed"]),
                episode["predicted_value"],
                episode["ground_truth"],
                episode["abs_error"],
                episode["rel_error"],
                int(episode["n_tool_calls"]),
                int(episode["n_retries"]),
                int(episode["repaired_after_fail"]),
                json.dumps(episode["initial_violation_codes"]),
                json.dumps(episode["final_violation_codes"]),
                int(episode["prompt_tokens"]),
                int(episode["completion_tokens"]),
                int(episode["total_tokens"]),
                float(episode["elapsed_seconds"]),
                time.time(),
            ),
        )
        ep_id = int(cur.lastrowid)
        for idx, st in enumerate(steps):
            cur.execute(
                """
                INSERT INTO steps (
                    episode_id, step_idx, state, tool_name, tool_args_json,
                    tool_output_json, verifier_passed, violation_codes_json,
                    llm_raw_output, prompt_tokens, completion_tokens, latency_s
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ep_id,
                    idx,
                    st["state"],
                    st.get("tool_name"),
                    json.dumps(st.get("tool_args"), ensure_ascii=False)
                    if st.get("tool_args") is not None
                    else None,
                    json.dumps(st.get("tool_output"), ensure_ascii=False)
                    if st.get("tool_output") is not None
                    else None,
                    None if st.get("verifier_passed") is None else int(st["verifier_passed"]),
                    json.dumps(st.get("violation_codes", [])),
                    st.get("llm_raw_output"),
                    int(st.get("prompt_tokens", 0)),
                    int(st.get("completion_tokens", 0)),
                    float(st.get("latency_s", 0.0)),
                ),
            )
        self.conn.commit()
        return ep_id

    def fetch_episodes(self, run_id: str) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM episodes WHERE run_id = ? ORDER BY episode_id ASC",
            (run_id,),
        ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["initial_violation_codes"] = json.loads(d["initial_violation_codes"])
            d["final_violation_codes"] = json.loads(d["final_violation_codes"])
            out.append(d)
        return out

    def fetch_steps_for_episode(self, episode_id: int) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM steps WHERE episode_id = ? ORDER BY step_idx ASC",
            (episode_id,),
        ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["tool_args"] = json.loads(d["tool_args_json"]) if d["tool_args_json"] else None
            d["tool_output"] = json.loads(d["tool_output_json"]) if d["tool_output_json"] else None
            d["violation_codes"] = json.loads(d["violation_codes_json"]) if d["violation_codes_json"] else []
            out.append(d)
        return out

    def close(self) -> None:
        self.conn.close()
