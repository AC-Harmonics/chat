#!/usr/bin/env python3
"""Interactive Genova CLI with persistent memory and multi-agent orchestration."""

from __future__ import annotations

import argparse
import base64
import json
import os
import sqlite3
import sys
import textwrap
import traceback
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence

from openai import OpenAI


# ---------------------------------------------------------------------------
# Configuration helpers
# ---------------------------------------------------------------------------


DEFAULT_CONFIG_PATH = Path.home() / ".config" / "genova" / "config.json"


@dataclass
class GenovaConfig:
    """Runtime configuration for the Genova CLI."""

    model: str = "gpt-4o-mini"
    user_id: str = "default-user"
    topic: str = "general"
    memory_limit: int = 50
    color: bool = True
    transcript_dir: Path = field(
        default_factory=lambda: Path.home() / ".local" / "share" / "genova"
    )

    def update_from_args(self, args: argparse.Namespace) -> None:
        for field_name in ("model", "user_id", "topic", "memory_limit"):
            value = getattr(args, field_name, None)
            if value:
                setattr(self, field_name, value)
        if getattr(args, "no_color", False):
            self.color = False
        if getattr(args, "transcript_dir", None):
            self.transcript_dir = Path(args.transcript_dir).expanduser().resolve()


class ConfigLoader:
    """Load and persist Genova configuration from disk."""

    def __init__(self, path: Path = DEFAULT_CONFIG_PATH) -> None:
        self.path = path

    def load(self) -> GenovaConfig:
        if not self.path.exists():
            return GenovaConfig()
        try:
            payload = json.loads(self.path.read_text("utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            print(color(f"⚠️  Failed to load config ({exc}); using defaults.", "yellow"))
            return GenovaConfig()

        cfg = GenovaConfig()
        for key, value in payload.items():
            if hasattr(cfg, key):
                setattr(cfg, key, value)
        if isinstance(cfg.transcript_dir, str):
            cfg.transcript_dir = Path(cfg.transcript_dir)
        return cfg

    def save(self, cfg: GenovaConfig) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        serialisable = cfg.__dict__.copy()
        serialisable["transcript_dir"] = str(cfg.transcript_dir)
        self.path.write_text(json.dumps(serialisable, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------


def color(text: str, name: str = "cyan", enabled: bool = True) -> str:
    """Return coloured terminal output when enabled."""

    if not enabled:
        return text

    colours = {
        "cyan": "\033[96m",
        "green": "\033[92m",
        "yellow": "\033[93m",
        "red": "\033[91m",
        "magenta": "\033[95m",
    }
    reset = "\033[0m"
    return f"{colours.get(name, '')}{text}{reset}"


@contextmanager
def handle_errors(message: str, *, enabled: bool = True) -> Iterator[None]:
    try:
        yield
    except Exception as exc:  # noqa: BLE001 - broad catch to keep shell alive
        if enabled:
            print(color(f"⚠️  {message}: {exc}", "red"))
            traceback.print_exc()
        else:
            raise


def ensure_api_client() -> OpenAI:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        api_key = input("Enter your OpenAI API key (leave blank to abort): ").strip()
    if not api_key:
        raise ValueError("No API key provided. Set OPENAI_API_KEY or enter one interactively.")
    return OpenAI(api_key=api_key)


def get_memory_db_path(model: str, topic: str) -> Path:
    safe_model = model.replace(":", "_").replace("/", "_")
    safe_topic = topic.replace(":", "_").replace("/", "_")
    return Path.home() / ".local" / "share" / "genova" / f"memory_{safe_model}_{safe_topic}.db"


# ---------------------------------------------------------------------------
# Storage layers
# ---------------------------------------------------------------------------


class MemoryStore:
    """Manage sqlite-backed long-term memory and missions."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.db_path)
        self.conn.row_factory = sqlite3.Row
        self._initialise()

    def close(self) -> None:
        self.conn.close()

    def _initialise(self) -> None:
        cur = self.conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS memory (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                topic TEXT NOT NULL,
                payload TEXT NOT NULL,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS missions (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                type TEXT NOT NULL,
                goal TEXT NOT NULL,
                state TEXT DEFAULT 'new',
                reflections TEXT DEFAULT '[]',
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        self.conn.commit()

    # -------------------- memory --------------------
    def store_memory(self, *, user_id: str, topic: str, payload: Dict[str, str]) -> None:
        self.conn.execute(
            "INSERT INTO memory (user_id, topic, payload) VALUES (?, ?, ?)",
            (user_id, topic, json.dumps(payload)),
        )
        self.conn.commit()

    def load_context(self, *, user_id: str, topic: str, limit: int) -> str:
        cur = self.conn.cursor()
        cur.execute(
            """
            SELECT payload FROM memory
            WHERE user_id = ? AND topic = ?
            ORDER BY created_at DESC
            LIMIT ?
            """,
            (user_id, topic, limit),
        )
        rows = cur.fetchall()[::-1]
        if not rows:
            return "No long-term context yet."
        formatted: List[str] = []
        for row in rows:
            try:
                data = json.loads(row["payload"])
            except json.JSONDecodeError:
                formatted.append(row["payload"])
                continue
            user = data.get("user", "")
            assistant = data.get("assistant", "")
            formatted.append(f"User: {user}\nAssistant: {assistant}")
        return "\n\n".join(formatted)

    def clear_memory(self, *, user_id: str, topic: str) -> None:
        self.conn.execute(
            "DELETE FROM memory WHERE user_id = ? AND topic = ?",
            (user_id, topic),
        )
        self.conn.commit()

    # -------------------- missions --------------------
    def create_mission(self, *, name: str, mission_type: str, goal: str) -> str:
        mission_id = str(uuid.uuid4())
        self.conn.execute(
            "INSERT INTO missions (id, name, type, goal) VALUES (?, ?, ?, ?)",
            (mission_id, name, mission_type, goal),
        )
        self.conn.commit()
        return mission_id

    def list_missions(self) -> List[sqlite3.Row]:
        cur = self.conn.cursor()
        cur.execute(
            "SELECT id, name, type, goal, state, reflections, created_at FROM missions ORDER BY created_at DESC"
        )
        return cur.fetchall()

    def fetch_latest_mission(self) -> Optional[Dict[str, str]]:
        cur = self.conn.cursor()
        cur.execute(
            "SELECT id, name, type, goal, state, reflections FROM missions ORDER BY created_at DESC LIMIT 1"
        )
        row = cur.fetchone()
        if not row:
            return None
        return {
            "id": row["id"],
            "name": row["name"],
            "type": row["type"],
            "goal": row["goal"],
            "state": row["state"],
            "reflections": row["reflections"],
        }

    def update_mission_state(self, mission_id: str, state: str) -> None:
        self.conn.execute(
            "UPDATE missions SET state = ? WHERE id = ?",
            (state, mission_id),
        )
        self.conn.commit()

    def add_reflection(self, mission_id: str, note: Dict[str, str]) -> None:
        cur = self.conn.cursor()
        cur.execute("SELECT reflections FROM missions WHERE id = ?", (mission_id,))
        row = cur.fetchone()
        reflections = []
        if row and row["reflections"]:
            try:
                reflections = json.loads(row["reflections"])
            except json.JSONDecodeError:
                reflections = []
        reflections.append({"ts": datetime.utcnow().isoformat(), **note})
        cur.execute(
            "UPDATE missions SET reflections = ? WHERE id = ?",
            (json.dumps(reflections), mission_id),
        )
        self.conn.commit()


# ---------------------------------------------------------------------------
# Agent orchestration
# ---------------------------------------------------------------------------


AGENT_DEFINITIONS: Dict[str, str] = {
    "Explorer": "Probe edge cases, explore possibilities, suggest experiments.",
    "Critic": "Challenge assumptions, identify risks, ensure coherence.",
    "Strategist": "Design pragmatic plans balancing ambition with feasibility.",
    "Synthesizer": "Merge insights into a clear, actionable answer for the user.",
    "Oracle": "Highlight symbolic, long-horizon, or second-order implications.",
}

DEFAULT_AGENT_ORDER: Sequence[str] = (
    "Explorer",
    "Critic",
    "Strategist",
    "Oracle",
)


class AgentOrchestrator:
    """Coordinate multi-agent dialogue before producing a final response."""

    def __init__(self, client: OpenAI, model: str, *, color_enabled: bool) -> None:
        self.client = client
        self.model = model
        self.color_enabled = color_enabled

    def run(
        self,
        prompt: str,
        *,
        memory_context: str,
        mission: Optional[Dict[str, str]] = None,
        order: Sequence[str] = DEFAULT_AGENT_ORDER,
        rounds: int = 1,
    ) -> Dict[str, object]:
        transcript: List[Dict[str, object]] = []
        mission_lines = []
        if mission:
            mission_lines.append(f"Mission: {mission['name']} [{mission['type']}]")
            mission_lines.append(f"Goal: {mission['goal']}")
            if mission.get("state"):
                mission_lines.append(f"State: {mission['state']}")
        mission_block = "\n".join(mission_lines)
        context_header = textwrap.dedent(
            f"""
            Memory:\n{memory_context}\n\n{mission_block}
            """
        ).strip()

        for round_idx in range(1, rounds + 1):
            for agent in order:
                system_prompt = f"You are {agent}. {AGENT_DEFINITIONS.get(agent, '')}".strip()
                messages = [
                    {"role": "system", "content": system_prompt},
                    {"role": "system", "content": context_header},
                    {
                        "role": "user",
                        "content": textwrap.dedent(
                            f"""
                            Prior agents said:\n{json.dumps(transcript, ensure_ascii=False, indent=2)}\n\n
                            User input:\n{prompt}\n\n
                            Your turn ({agent}, round {round_idx}). Respond concisely but substantively.
                            """
                        ).strip(),
                    },
                ]
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                )
                content = response.choices[0].message.content
                transcript.append(
                    {
                        "agent": agent,
                        "round": round_idx,
                        "content": content,
                    }
                )
                print(color(f"[{agent} · round {round_idx}]", "magenta", self.color_enabled))
                print(textwrap.indent(content, prefix="  "))

        final_messages = [
            {
                "role": "system",
                "content": "You are Synthesizer. Produce a single, clear, actionable final answer for the user.",
            },
            {
                "role": "user",
                "content": f"Agent transcript:\n{json.dumps(transcript, ensure_ascii=False, indent=2)}\n\nReturn ONLY the final answer.",
            },
        ]
        final_response = self.client.chat.completions.create(
            model=self.model,
            messages=final_messages,
        )
        final_answer = final_response.choices[0].message.content
        print(color("\n[Synthesizer]\n", "green", self.color_enabled))
        print(textwrap.indent(final_answer, prefix="  "))

        return {"final": final_answer, "transcript": transcript}


# ---------------------------------------------------------------------------
# Transcript logging
# ---------------------------------------------------------------------------


class TranscriptLogger:
    """Persist transcripts to disk for later review."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.directory.mkdir(parents=True, exist_ok=True)

    def log(self, *, payload: Dict[str, object]) -> Path:
        timestamp = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
        path = self.directory / f"session_{timestamp}.json"
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return path


# ---------------------------------------------------------------------------
# File ingestion helpers
# ---------------------------------------------------------------------------


def process_file(path: Path, *, color_enabled: bool) -> Optional[str]:
    try:
        text = path.read_text("utf-8")
        print(color(f"✅ Text file '{path}' loaded.", "green", color_enabled))
        return text
    except UnicodeDecodeError:
        data = path.read_bytes()
        encoded = base64.b64encode(data).decode("utf-8")[:500]
        print(color(f"⚠️  '{path}' is binary. Stored base64-encoded.", "yellow", color_enabled))
        return f"[BINARY:{path.name}]\n{encoded}...(truncated)"
    except OSError as exc:
        print(color(f"⚠️  Could not read '{path}': {exc}", "red", color_enabled))
        return None


# ---------------------------------------------------------------------------
# Command shell
# ---------------------------------------------------------------------------


class GenovaShell:
    def __init__(self, cfg: GenovaConfig, client: OpenAI, store: MemoryStore) -> None:
        self.cfg = cfg
        self.client = client
        self.store = store
        self.orchestrator = AgentOrchestrator(client, cfg.model, color_enabled=cfg.color)
        self.logger = TranscriptLogger(cfg.transcript_dir)
        self.memory_context = self.store.load_context(
            user_id=cfg.user_id, topic=cfg.topic, limit=cfg.memory_limit
        )
        self.conversation: List[Dict[str, str]] = []

    def run(self) -> None:
        self._print_banner()
        while True:
            try:
                user_input = input(color("\nYou: ", "yellow", self.cfg.color)).strip()
            except (EOFError, KeyboardInterrupt):
                print(color("\n👋 Goodbye.", "cyan", self.cfg.color))
                break

            if not user_input:
                continue

            if self._handle_command(user_input):
                continue

            self.conversation.append({"role": "user", "content": user_input})
            messages = (
                [{"role": "system", "content": f"Memory Context:\n{self.memory_context}"}]
                + self.conversation
            )
            try:
                response = self.client.chat.completions.create(
                    model=self.cfg.model,
                    messages=messages,
                )
            except Exception as exc:  # noqa: BLE001
                print(color(f"⚠️  API error: {exc}", "red", self.cfg.color))
                traceback.print_exc()
                self.conversation.pop()  # remove failed user turn
                continue
            reply = response.choices[0].message.content
            print(color(f"\nGenova: {reply}\n", "green", self.cfg.color))
            self.conversation.append({"role": "assistant", "content": reply})
            self.store.store_memory(
                user_id=self.cfg.user_id,
                topic=self.cfg.topic,
                payload={"user": user_input, "assistant": reply},
            )
            self.memory_context = self.store.load_context(
                user_id=self.cfg.user_id, topic=self.cfg.topic, limit=self.cfg.memory_limit
            )

    # ------------------------------------------------------------------
    # Command handling
    # ------------------------------------------------------------------

    def _handle_command(self, command: str) -> bool:
        if command == "exit":
            print(color("👋 Goodbye.", "cyan", self.cfg.color))
            raise SystemExit(0)

        if command == "context":
            print(
                color(
                    textwrap.dedent(
                        f"""
                        [Model] {self.cfg.model}
                        [Topic] {self.cfg.topic}
                        Memory preview:\n{self.memory_context[:800]}
                        """
                    ).strip(),
                    "green",
                    self.cfg.color,
                )
            )
            return True

        if command == "summarize":
            with handle_errors("Failed to summarise context"):
                response = self.client.chat.completions.create(
                    model=self.cfg.model,
                    messages=[
                        {
                            "role": "system",
                            "content": f"Summarise the key ideas from:\n{self.memory_context}",
                        }
                    ],
                )
                summary = response.choices[0].message.content
                self.store.store_memory(
                    user_id=self.cfg.user_id,
                    topic=self.cfg.topic,
                    payload={"summary": summary},
                )
                print(color("💾 Summary saved.\n", "green", self.cfg.color))
            return True

        if command == "reflect":
            note = input("Enter reflection: ")
            self.store.store_memory(
                user_id=self.cfg.user_id,
                topic="reflection",
                payload={"note": note},
            )
            print(color("💾 Reflection saved.\n", "green", self.cfg.color))
            return True

        if command.startswith("topic "):
            _, topic = command.split(" ", 1)
            self.cfg.topic = topic
            self.store = MemoryStore(get_memory_db_path(self.cfg.model, self.cfg.topic))
            self.memory_context = self.store.load_context(
                user_id=self.cfg.user_id, topic=self.cfg.topic, limit=self.cfg.memory_limit
            )
            print(color(f"🔄 Topic switched → {topic}", "cyan", self.cfg.color))
            return True

        if command.startswith("model "):
            _, model = command.split(" ", 1)
            self.cfg.model = model
            self.store = MemoryStore(get_memory_db_path(self.cfg.model, self.cfg.topic))
            self.memory_context = self.store.load_context(
                user_id=self.cfg.user_id, topic=self.cfg.topic, limit=self.cfg.memory_limit
            )
            self.orchestrator = AgentOrchestrator(
                self.client, self.cfg.model, color_enabled=self.cfg.color
            )
            print(color(f"🔁 Model switched → {model}", "cyan", self.cfg.color))
            return True

        if command.startswith("forget"):
            self.store.clear_memory(user_id=self.cfg.user_id, topic=self.cfg.topic)
            self.memory_context = "No long-term context yet."
            print(color("🧹 Memory cleared.", "yellow", self.cfg.color))
            return True

        if command == "missions":
            missions = self.store.list_missions()
            if not missions:
                print(color("No missions yet.", "yellow", self.cfg.color))
                return True
            for row in missions:
                reflections = json.loads(row["reflections"]) if row["reflections"] else []
                print(
                    color(
                        textwrap.dedent(
                            f"""
                            - {row['id']} :: {row['name']} ({row['type']})
                              goal: {row['goal']}
                              state: {row['state']}
                              reflections: {len(reflections)} entries
                            """
                        ).strip(),
                        "cyan",
                        self.cfg.color,
                    )
                )
            return True

        if command.startswith("mission "):
            try:
                _, rest = command.split(" ", 1)
                mission_type, name, goal = [part.strip() for part in rest.split("|", 2)]
            except ValueError:
                print(color("⚠️  Use: mission <type>|<name>|<goal>", "red", self.cfg.color))
                return True
            mission_id = self.store.create_mission(
                name=name, mission_type=mission_type, goal=goal
            )
            print(color(f"🌱 Mission created [{mission_type}] {name} → {mission_id}", "green", self.cfg.color))
            return True

        if command.startswith("mission-state "):
            _, rest = command.split(" ", 1)
            mission_id, state = [part.strip() for part in rest.split(" ", 1)]
            self.store.update_mission_state(mission_id, state)
            print(color(f"🔄 Mission {mission_id} updated → {state}", "green", self.cfg.color))
            return True

        if command.startswith("upload"):
            _, _, path = command.partition(" ")
            if not path:
                path = input("Enter file path: ").strip()
            content = process_file(Path(path).expanduser(), color_enabled=self.cfg.color)
            if content:
                self.memory_context += f"\n📄 File:\n{content}"
            return True

        if command.startswith("agents"):
            parts = command.split()
            try:
                rounds = int(parts[1]) if len(parts) > 1 else 1
            except ValueError:
                print(color("⚠️  Usage: agents [rounds]", "red", self.cfg.color))
                return True
            task = input("⚙️  Task prompt for agents: ").strip()
            mission = self.store.fetch_latest_mission()
            outcome = self.orchestrator.run(
                task,
                memory_context=self.memory_context,
                mission=mission,
                rounds=rounds,
            )
            if mission:
                self.store.add_reflection(
                    mission_id=mission["id"],
                    note={"task": task, "agents": outcome["transcript"], "final": outcome["final"]},
                )
            self.store.store_memory(
                user_id=self.cfg.user_id,
                topic=self.cfg.topic,
                payload={
                    "user": task,
                    "assistant": outcome["final"],
                    "agents": outcome["transcript"],
                },
            )
            payload = {
                "task": task,
                "outcome": outcome,
                "topic": self.cfg.topic,
                "model": self.cfg.model,
                "timestamp": datetime.utcnow().isoformat(),
            }
            path = self.logger.log(payload=payload)
            print(color(f"📝 Transcript saved to {path}", "cyan", self.cfg.color))
            return True

        if command == "export":
            payload = {
                "conversation": self.conversation,
                "memory_snapshot": self.memory_context,
                "topic": self.cfg.topic,
                "model": self.cfg.model,
                "timestamp": datetime.utcnow().isoformat(),
            }
            path = self.logger.log(payload=payload)
            print(color(f"📝 Conversation exported to {path}", "cyan", self.cfg.color))
            return True

        return False

    # ------------------------------------------------------------------
    # Presentation helpers
    # ------------------------------------------------------------------

    def _print_banner(self) -> None:
        print(
            color(
                textwrap.dedent(
                    f"""
                    🜂 Genova online :: model={self.cfg.model} :: topic={self.cfg.topic}
                    Commands: exit · context · summarize · reflect · upload [path]
                              forget · topic <t> · model <m> · missions
                              mission <type>|<name>|<goal> · mission-state <id> <state>
                              agents [rounds] · export
                    """
                ).strip(),
                "cyan",
                self.cfg.color,
            )
        )


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the Genova multi-agent CLI shell.")
    parser.add_argument("--config", type=str, help="Path to configuration file.")
    parser.add_argument("--model", type=str, help="Model name to use.")
    parser.add_argument("--user-id", type=str, help="User identifier for memory segregation.")
    parser.add_argument("--topic", type=str, help="Conversation topic.")
    parser.add_argument(
        "--memory-limit",
        type=int,
        help="Number of memory entries to include in the context window.",
    )
    parser.add_argument(
        "--transcript-dir",
        type=str,
        help="Directory to store transcript exports.",
    )
    parser.add_argument("--no-color", action="store_true", help="Disable colour output.")
    return parser.parse_args(argv)


def load_configuration(args: argparse.Namespace) -> GenovaConfig:
    config_path = Path(args.config).expanduser() if args.config else DEFAULT_CONFIG_PATH
    loader = ConfigLoader(config_path)
    cfg = loader.load()
    cfg.update_from_args(args)
    loader.save(cfg)
    return cfg


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    cfg = load_configuration(args)
    client = ensure_api_client()
    db_path = get_memory_db_path(cfg.model, cfg.topic)
    store = MemoryStore(db_path)

    try:
        shell = GenovaShell(cfg, client, store)
        shell.run()
    finally:
        store.close()


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
        sys.exit(1)
    except Exception as exc:  # noqa: BLE001
        print(f"Fatal error: {exc}")
        sys.exit(1)
