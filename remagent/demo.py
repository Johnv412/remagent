"""
`remagent demo`: see RemAgent work in the first minute.

Creates a local SQLite database, loads the small starter brain bundled with
the package (remagent/data/starter_brain.json, an invented project), and
shows what recall looks like. Needs no API key and makes no network call:
nothing here talks to an LLM provider or to anything else.
"""

import contextlib
import io
import json
import os
from importlib import resources
from typing import List, Tuple

from remagent.governor import TokenBudgetGovernor
from remagent.schemas import Fact, MemoryProfile, OperationalRule
from remagent.storage.sqlite import SQLiteStorageAdapter

DEFAULT_DEMO_DB = "remagent_demo.db"
DEFAULT_DEMO_AGENT = "demo"
STARTER_BRAIN_FILE = "starter_brain.json"
DOCS_URL = "https://github.com/Johnv412/remagent#readme"
ISSUES_URL = "https://github.com/Johnv412/remagent/issues"


class DemoError(RuntimeError):
    """The demo could not run; nothing was written."""


def load_starter_brain(agent_id: str = DEFAULT_DEMO_AGENT) -> MemoryProfile:
    """Read the bundled starter brain. Timestamps are stamped now, so the
    demo memory is not instantly aged out by `remagent decay`."""
    try:
        raw = resources.files("remagent").joinpath("data", STARTER_BRAIN_FILE).read_text(encoding="utf-8")
        data = json.loads(raw)
        return MemoryProfile(
            agent_id=agent_id,
            facts=[Fact(**f) for f in data["facts"]],
            rules=[OperationalRule(**r) for r in data["rules"]],
        )
    except Exception as exc:  # missing file, bad JSON, schema drift
        raise DemoError(f"bundled starter brain could not be loaded: {exc}") from exc


def supersession_pairs(profile: MemoryProfile) -> List[Tuple[Fact, Fact]]:
    """(old fact, the fact that replaced it) for every superseded fact."""
    by_id = {f.id: f for f in profile.facts}
    return [
        (f, by_id[f.superseded_by])
        for f in profile.facts
        if not f.is_active and f.superseded_by in by_id
    ]


async def seed_demo(db_path: str, agent_id: str = DEFAULT_DEMO_AGENT, force: bool = False) -> MemoryProfile:
    """Create db_path and load the starter brain into it.

    An existing file is never touched unless force is set, in which case it
    is replaced. Returns the profile as read back from the new database.
    """
    profile = load_starter_brain(agent_id)
    if os.path.isdir(db_path):
        raise DemoError(f"{db_path} is a directory; pass a file path with --db.")
    if os.path.exists(db_path):
        if not force:
            raise DemoError(
                f"{db_path} already exists and was left untouched. "
                f"Pick another path with --db, or pass --force to replace it."
            )
        for suffix in ("", "-wal", "-shm"):
            with contextlib.suppress(FileNotFoundError):
                os.remove(db_path + suffix)
    parent = os.path.dirname(os.path.abspath(db_path))
    if not os.path.isdir(parent):
        raise DemoError(f"directory {parent} does not exist.")

    storage = SQLiteStorageAdapter(db_path=db_path)
    try:
        # The adapter warns on stderr when it creates an empty database; here
        # creating one is the point, so that warning would only confuse.
        with contextlib.redirect_stderr(io.StringIO()):
            await storage.initialize()
        await storage.save_memory_profile(profile)
        return await storage.load_memory_profile(agent_id=agent_id)
    except Exception as exc:
        raise DemoError(f"could not write {db_path}: {exc}") from exc
    finally:
        await storage.close()


def render_demo(profile: MemoryProfile, db_path: str) -> str:
    """The text `remagent demo` prints after seeding."""
    active = [f for f in profile.facts if f.is_active]
    rules = [r for r in profile.rules if r.is_active]
    pairs = supersession_pairs(profile)
    injection = TokenBudgetGovernor().build_budgeted_prompt_injection(profile=profile)
    flags = f"--db {db_path} --agent {profile.agent_id}"

    lines = [
        f"🧠 [RemAgent demo] Starter brain loaded into {os.path.abspath(db_path)}",
        f"   {len(active)} active facts, {len(rules)} rules, {len(pairs)} superseded facts kept as history.",
        "   It describes Lanternfish, an invented project. No API key was used and nothing left this machine.",
        "",
        "── What your agent gets at the start of a session (remagent recall) ──",
        injection.strip("\n"),
        "",
        "── Contradiction resolution: old facts are kept, switched off, and point at their replacement ──",
    ]
    for old, new in pairs:
        lines.append(f"   • {old.entity}.{old.attribute}: {old.value}  →  {new.value}")
        lines.append(f"       old fact {old.id}: is_active=False, superseded_by={old.superseded_by}")
    lines += [
        "   Recall above shows only the current value, so the agent never has to guess between the two.",
        "",
        "── Try it ──",
        f"   remagent recall {flags} --query \"database\"",
        f"   remagent status {flags}",
        f"   remagent export --markdown {flags}",
        "",
        "── Next: a real dream on your own words (this step needs an LLM key) ──",
        "   1. export ANTHROPIC_API_KEY=...   (or OPENAI_API_KEY, XAI_API_KEY, GEMINI_API_KEY)",
        f"   2. remagent log --role user --content \"We moved TideService to port 9000.\" --db {db_path}",
        f"   3. remagent dream {flags}",
        f"   4. remagent recall {flags}     (8090 should now be superseded by 9000)",
        "",
        f"   Docs: {DOCS_URL}",
        f"   Problem or idea? {ISSUES_URL} (never paste API keys into an issue)",
    ]
    return "\n".join(lines)
