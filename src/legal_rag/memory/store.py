from __future__ import annotations

import json
import re
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"[A-Za-z0-9]+", (text or "").lower()))


# Fallback only: follow-ups are normally rewritten by the LLM (agent "contextualize" node).
# Words that point back at an earlier turn, matched as whole words ("it" must not match
# "limitation" or "suit"). DECISION: length alone is not a signal - "What does Section 302
# IPC say?" is short and self-contained; attaching the previous question to it only adds noise
# to retrieval when the user changes topic. A follow-up must refer back explicitly.
_FOLLOW_UP_RE = re.compile(
    r"\b(?:it|its|those|this|these|them|they|same|above|previous|earlier|former|latter"
    r"|what about|how about|and then|then what)\b"
    # bare "that" is usually a conjunction ("a clause that…"); only "that section" etc. refers back
    r"|\bthat\s+(?:section|clause|article|provision|rule|act|case|judgment|order|one|point|answer)\b"
    r"|^(?:and|also|but|so)\b",
    re.IGNORECASE,
)


def _is_follow_up_question(query: str) -> bool:
    return bool(_FOLLOW_UP_RE.search((query or "").strip()))


@dataclass
class MemoryTurn:
    role: str
    content: str
    created_at: str


class MemoryManager:
    """
    Lightweight persistent memory for an agentic RAG chatbot.

    Stores:
    - recent conversation turns
    - explicit remembered facts
    - persistent preferences
    """

    def __init__(
        self,
        db_path: str,
        profile_id: str = "default",
        *,
        recent_turns: int,
        max_facts: int,
        enabled: bool = True,
        session_id: str | None = None,
    ):
        self.db_path = Path(db_path)
        self.profile_id = profile_id
        self.recent_turns = int(recent_turns)
        self.max_facts = int(max_facts)
        self.enabled = bool(enabled)
        self.session_id = session_id or f"{datetime.now(UTC).strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}"

        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()
        self._ensure_session()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    profile_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )

            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS turns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    profile_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    metadata TEXT,
                    created_at TEXT NOT NULL
                )
                """
            )

            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS preferences (
                    profile_id TEXT PRIMARY KEY,
                    data TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )

            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS facts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    profile_id TEXT NOT NULL,
                    fact TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )

            conn.commit()

    def _ensure_session(self) -> None:
        if not self.enabled:
            return

        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO sessions (session_id, profile_id, created_at, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    updated_at=excluded.updated_at
                """,
                (self.session_id, self.profile_id, now, now),
            )
            conn.commit()

    def _update_session_touch(self) -> None:
        if not self.enabled:
            return
        with self._connect() as conn:
            conn.execute(
                "UPDATE sessions SET updated_at=? WHERE session_id=?",
                (_utc_now(), self.session_id),
            )
            conn.commit()

    def set_preference(self, key: str, value: Any) -> None:
        if not self.enabled:
            return

        with self._connect() as conn:
            cur = conn.execute(
                "SELECT data FROM preferences WHERE profile_id=?",
                (self.profile_id,),
            )
            row = cur.fetchone()
            data = json.loads(row["data"]) if row else {}
            data[key] = value

            conn.execute(
                """
                INSERT INTO preferences (profile_id, data, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(profile_id) DO UPDATE SET
                    data=excluded.data,
                    updated_at=excluded.updated_at
                """,
                (self.profile_id, json.dumps(data, ensure_ascii=False), _utc_now()),
            )
            conn.commit()

    def get_preferences(self) -> dict[str, Any]:
        if not self.enabled:
            return {}

        with self._connect() as conn:
            cur = conn.execute(
                "SELECT data FROM preferences WHERE profile_id=?",
                (self.profile_id,),
            )
            row = cur.fetchone()
            if not row:
                return {}
            try:
                return json.loads(row["data"])
            except (json.JSONDecodeError, TypeError):
                return {}

    def add_fact(self, fact: str) -> None:
        if not self.enabled:
            return

        fact = (fact or "").strip()
        if not fact:
            return

        with self._connect() as conn:
            # Avoid exact duplicates
            cur = conn.execute(
                "SELECT 1 FROM facts WHERE profile_id=? AND LOWER(fact)=LOWER(?) LIMIT 1",
                (self.profile_id, fact),
            )
            if cur.fetchone():
                return

            conn.execute(
                """
                INSERT INTO facts (profile_id, fact, created_at)
                VALUES (?, ?, ?)
                """,
                (self.profile_id, fact, _utc_now()),
            )
            conn.commit()

    def delete_fact_like(self, text: str) -> None:
        if not self.enabled:
            return

        text = (text or "").strip()
        if not text:
            return

        with self._connect() as conn:
            conn.execute(
                """
                DELETE FROM facts
                WHERE profile_id=? AND LOWER(fact) LIKE ?
                """,
                (self.profile_id, f"%{text.lower()}%"),
            )
            conn.commit()

    def get_facts(self, limit: int = 10) -> list[str]:
        if not self.enabled:
            return []

        with self._connect() as conn:
            cur = conn.execute(
                """
                SELECT fact
                FROM facts
                WHERE profile_id=?
                ORDER BY id DESC
                LIMIT ?
                """,
                (self.profile_id, int(limit)),
            )
            return [row["fact"] for row in cur.fetchall()]

    def add_turn(
        self,
        role: str,
        content: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if not self.enabled:
            return

        content = (content or "").strip()
        if not content:
            return

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO turns (profile_id, session_id, role, content, metadata, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    self.profile_id,
                    self.session_id,
                    role,
                    content,
                    json.dumps(metadata or {}, ensure_ascii=False),
                    _utc_now(),
                ),
            )
            conn.commit()

        self._update_session_touch()

    def get_recent_turns(self, limit: int | None = None) -> list[MemoryTurn]:
        if not self.enabled:
            return []

        limit = int(limit or self.recent_turns)

        with self._connect() as conn:
            cur = conn.execute(
                """
                SELECT role, content, created_at
                FROM turns
                WHERE profile_id=? AND session_id=?
                ORDER BY id DESC
                LIMIT ?
                """,
                (self.profile_id, self.session_id, limit),
            )
            rows = [MemoryTurn(row["role"], row["content"], row["created_at"]) for row in cur.fetchall()]
            return list(reversed(rows))

    def capture_explicit_memory_request(self, text: str) -> dict[str, str] | None:
        """
        Detects user instructions like:
        - remember that ...
        - forget that ...

        Returns a small acknowledgement payload if it handled a memory command.
        """
        if not self.enabled:
            return None

        text = (text or "").strip()
        if not text:
            return None

        remember_match = re.search(r"(?i)\bremember that\b[:\s]*(.+)", text)
        if remember_match:
            fact = remember_match.group(1).strip().rstrip(".")
            if fact:
                self.add_fact(fact)
                return {
                    "type": "remember",
                    "message": "Got it - I’ll remember that.",
                }

        forget_match = re.search(r"(?i)\bforget that\b[:\s]*(.+)", text)
        if forget_match:
            fact = forget_match.group(1).strip().rstrip(".")
            if fact:
                self.delete_fact_like(fact)
                return {
                    "type": "forget",
                    "message": "Done - I’ll forget that.",
                }

        return None

    def update_preferences_from_text(self, text: str) -> None:
        """
        Tiny heuristic preference updater.
        """
        if not self.enabled:
            return

        q = (text or "").lower()

        if any(x in q for x in ("one word", "one sentence", "only", "concise", "short answer")):
            self.set_preference("answer_style", "short")

        if any(x in q for x in ("detailed", "explain in detail", "long answer")):
            self.set_preference("answer_style", "detailed")

        if "chain of thought" in q:
            self.set_preference("template_name", "chain_of_thought_legal")

        if "default qa" in q:
            self.set_preference("template_name", "default_qa")

    def resolve_query(self, query: str) -> str:
        """
        If the query is a follow-up, inject a small amount of recent context
        so retrieval can understand it better.
        """
        if not self.enabled:
            return query

        query = (query or "").strip()
        if not query:
            return query

        if not _is_follow_up_question(query):
            return query

        recent = self.get_recent_turns(limit=self.recent_turns)
        if not recent:
            return query

        last_user_turn = next((t.content for t in reversed(recent) if t.role == "user"), "")
        if not last_user_turn:
            return query

        return f"{query}\n\nPrevious conversation context: {last_user_turn}"

    def history_text(self) -> str:
        """The session's recent turns as 'User: …' / 'Assistant: …' lines ("" when none)."""
        lines = []
        for turn in self.get_recent_turns(limit=self.recent_turns):
            role = "User" if turn.role.lower() == "user" else "Assistant"
            lines.append(f"{role}: {turn.content}")
        return "\n".join(lines)

    def build_context(self, query: str) -> str:
        """
        Build a compact memory block for the generator prompt.
        """
        if not self.enabled:
            return ""

        parts: list[str] = []

        prefs = self.get_preferences()
        if prefs:
            pref_lines = [f"- {k}: {v}" for k, v in prefs.items()]
            parts.append("[User preferences]\n" + "\n".join(pref_lines))

        facts = self.get_facts(limit=self.max_facts)
        if facts:
            fact_lines = [f"- {fact}" for fact in facts]
            parts.append("[Long-term memory]\n" + "\n".join(fact_lines))

        recent = self.get_recent_turns(limit=self.recent_turns)
        if recent:
            turn_lines = []
            for turn in recent:
                role = "User" if turn.role.lower() == "user" else "Assistant"
                turn_lines.append(f"{role}: {turn.content}")
            parts.append("[Recent conversation]\n" + "\n".join(turn_lines))

        return "\n\n".join(parts).strip()

    def record_user_and_assistant_turn(
        self,
        user_text: str,
        assistant_text: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """
        Store a full interaction and update memory heuristics.
        """
        if not self.enabled:
            return

        self.update_preferences_from_text(user_text)
        self.capture_explicit_memory_request(user_text)
        self.add_turn("user", user_text, metadata=metadata)
        self.add_turn("assistant", assistant_text, metadata=metadata)
