"""
Tests for `remagent demo` — the keyless, offline starter brain.

The demo must work with no provider key, never overwrite an existing file
unless told to, ship a starter brain that satisfies the supersession
invariant, and leave a database the other commands can read.
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from importlib import resources

from remagent.demo import (
    DEFAULT_DEMO_AGENT, DEFAULT_DEMO_DB, DemoError,
    load_starter_brain, render_demo, seed_demo, supersession_pairs,
)
from remagent.doctor import find_erasure_orphans
from remagent.storage.sqlite import SQLiteStorageAdapter

PROVIDER_ENV_VARS = (
    "GEMINI_API_KEY", "GOOGLE_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "XAI_API_KEY",
    "REMAGENT_PROVIDER", "REMAGENT_MODEL", "REMAGENT_DB", "REMAGENT_AGENT",
)
KEYLESS_ENV = {k: v for k, v in os.environ.items() if k not in PROVIDER_ENV_VARS}


def run_cli(*cli_args: str, cwd: str, env=None) -> subprocess.CompletedProcess:
    args = ["remagent", *cli_args]
    return subprocess.run(
        [sys.executable, "-c",
         f"import sys; sys.argv = {args!r}; from remagent.cli import main; main()"],
        capture_output=True, text=True, timeout=60, cwd=cwd, env=env or KEYLESS_ENV,
    )


class TestStarterBrain(unittest.TestCase):

    def test_data_file_is_packaged_and_valid_json(self):
        raw = resources.files("remagent").joinpath("data", "starter_brain.json").read_text(encoding="utf-8")
        data = json.loads(raw)
        self.assertIn("facts", data)
        self.assertIn("rules", data)

    def test_size_and_shape(self):
        profile = load_starter_brain()
        active = [f for f in profile.facts if f.is_active]
        self.assertEqual(profile.agent_id, DEFAULT_DEMO_AGENT)
        self.assertTrue(10 <= len(active) <= 15, len(active))
        self.assertTrue(3 <= len(profile.rules) <= 6, len(profile.rules))
        self.assertEqual(len({f.id for f in profile.facts}), len(profile.facts))

    def test_superseded_facts_point_at_active_replacements(self):
        profile = load_starter_brain()
        pairs = supersession_pairs(profile)
        self.assertGreaterEqual(len(pairs), 1)
        for old, new in pairs:
            self.assertFalse(old.is_active)
            self.assertTrue(new.is_active)
            self.assertEqual(old.superseded_by, new.id)
            self.assertEqual((old.entity, old.attribute), (new.entity, new.attribute))
            self.assertNotEqual(old.value, new.value)
        # Every inactive fact in the starter brain is a superseded one, and
        # the doctor's erasure invariant holds for the whole set.
        self.assertEqual(len(pairs), len([f for f in profile.facts if not f.is_active]))
        self.assertEqual(find_erasure_orphans([f.model_dump() for f in profile.facts]), [])

    def test_no_secrets_or_contact_details(self):
        raw = resources.files("remagent").joinpath("data", "starter_brain.json").read_text(encoding="utf-8")
        for needle in ("@", "sk-", "de_", "api_key", "password", "token"):
            self.assertNotIn(needle, raw.lower())


class TestSeedDemo(unittest.IsolatedAsyncioTestCase):

    async def asyncSetUp(self):
        self.dir = tempfile.mkdtemp(prefix="demo_test_")
        self.db_path = os.path.join(self.dir, "demo.db")

    async def asyncTearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    async def test_seed_round_trips_through_sqlite(self):
        profile = await seed_demo(self.db_path)
        expected = load_starter_brain()
        self.assertEqual([f.id for f in profile.facts], [f.id for f in expected.facts])
        self.assertEqual([r.id for r in profile.rules], [r.id for r in expected.rules])
        # Not a dream: the demo must not claim one happened.
        self.assertIsNone(profile.last_dream_at)

        storage = SQLiteStorageAdapter(db_path=self.db_path)
        await storage.initialize()
        try:
            self.assertEqual(await storage.get_unconsolidated_turns(), [])
        finally:
            await storage.close()

    async def test_existing_file_is_never_overwritten_without_force(self):
        with open(self.db_path, "wb") as fh:
            fh.write(b"precious")
        with self.assertRaises(DemoError):
            await seed_demo(self.db_path)
        with open(self.db_path, "rb") as fh:
            self.assertEqual(fh.read(), b"precious")

    async def test_force_replaces_existing_file(self):
        with open(self.db_path, "wb") as fh:
            fh.write(b"old")
        profile = await seed_demo(self.db_path, force=True)
        self.assertEqual(len(profile.facts), len(load_starter_brain().facts))

    async def test_missing_parent_directory_fails_without_creating_it(self):
        target = os.path.join(self.dir, "nope", "demo.db")
        with self.assertRaises(DemoError):
            await seed_demo(target)
        self.assertFalse(os.path.exists(os.path.dirname(target)))

    async def test_render_shows_recall_supersession_and_next_step(self):
        profile = await seed_demo(self.db_path)
        text = render_demo(profile, self.db_path)
        self.assertIn("[REMAGENT DETERMINISTIC MEMORY CONTEXT]", text)
        self.assertIn("Lanternfish.database = PostgreSQL 16", text)
        self.assertNotIn("Lanternfish.database = MySQL", text)   # superseded: not in recall
        self.assertIn("MySQL  →  PostgreSQL 16", text)             # but shown as history
        self.assertIn("superseded_by=starter-fact-04", text)
        self.assertIn("remagent dream", text)
        self.assertIn("https://github.com/Johnv412/remagent", text)


class TestDemoCli(unittest.TestCase):

    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="demo_cli_test_")

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_keyless_demo_creates_default_db_in_cwd(self):
        proc = run_cli("demo", cwd=self.dir)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertTrue(os.path.exists(os.path.join(self.dir, DEFAULT_DEMO_DB)))
        self.assertIn("TideService.port = 8090", proc.stdout)
        self.assertNotIn("NEW EMPTY database", proc.stderr)

    def test_second_run_refuses_and_force_replaces(self):
        self.assertEqual(run_cli("demo", cwd=self.dir).returncode, 0)
        again = run_cli("demo", cwd=self.dir)
        self.assertEqual(again.returncode, 1)
        self.assertIn("already exists", again.stderr)
        self.assertEqual(again.stdout, "")
        self.assertEqual(run_cli("demo", "--force", cwd=self.dir).returncode, 0)

    def test_demo_ignores_remagent_db_env(self):
        real = os.path.join(self.dir, "real_brain.db")
        proc = run_cli("demo", cwd=self.dir, env={**KEYLESS_ENV, "REMAGENT_DB": real})
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertFalse(os.path.exists(real))
        self.assertTrue(os.path.exists(os.path.join(self.dir, DEFAULT_DEMO_DB)))

    def test_other_commands_read_the_demo_db(self):
        self.assertEqual(run_cli("demo", cwd=self.dir).returncode, 0)
        recall = run_cli("recall", "--db", DEFAULT_DEMO_DB, "--agent", "demo", "--format", "json", cwd=self.dir)
        self.assertEqual(recall.returncode, 0, recall.stderr)
        payload = json.loads(recall.stdout)
        self.assertEqual(len(payload["facts"]), 13)
        self.assertEqual(len(payload["rules"]), 4)
        status = run_cli("status", "--db", DEFAULT_DEMO_DB, "--agent", "demo", cwd=self.dir)
        self.assertEqual(status.returncode, 0, status.stderr)
        self.assertIn("Active Facts (13)", status.stdout)


if __name__ == "__main__":
    unittest.main()
