"""
Unit & Integration Tests for Claude Code MCP Server and Configuration Hooks.
Verifies tool registration, execution, hook generation, and CLI subcommands.
"""

import asyncio
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from unittest import mock

from remagent.daemon import DreamDaemon
from remagent.engine.synthesizer import DreamSynthesisError
from remagent.schemas import Fact, OperationalRule, RawTurnLog, MemoryProfile
from remagent.storage.sqlite import SQLiteStorageAdapter
from remagent.integrations.claude_code import create_claude_mcp_server
from remagent.integrations.claude_hooks import (
    detect_native_auto_memory,
    generate_claude_configuration,
)


class TestClaudeIntegrationSuite(unittest.IsolatedAsyncioTestCase):

    async def asyncSetUp(self):
        self.temp_dir = tempfile.mkdtemp(prefix="claude_test_")
        self.db_path = os.path.join(self.temp_dir, "test_claude_mem.db")
        self.storage = SQLiteStorageAdapter(db_path=self.db_path)
        await self.storage.initialize()

    async def asyncTearDown(self):
        await self.storage.close()
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    async def test_mcp_server_tools_registered(self):
        server = create_claude_mcp_server(
            name="test_remagent",
            default_db_path=self.db_path,
            default_agent_id="test_claude_agent",
        )
        self.assertIsNotNone(server)

        # Verify tool registration via tool manager
        tool_names = list(server._tool_manager._tools.keys())
        self.assertIn("remagent_recall", tool_names)
        self.assertIn("remagent_log", tool_names)
        self.assertIn("remagent_dream", tool_names)

    async def test_mcp_log_and_recall_tools(self):
        server = create_claude_mcp_server(
            name="test_remagent",
            default_db_path=self.db_path,
            default_agent_id="test_claude_agent",
        )

        # 1. Log a turn via MCP tool call
        log_result = await server.call_tool(
            "remagent_log",
            {
                "role": "user",
                "content": "Configure backend to use FastAPI with Python 3.11",
                "session_id": "claude_session_1",
                "agent_id": "test_claude_agent",
                "db_path": self.db_path,
            },
        )
        self.assertFalse(log_result.is_error)
        
        # Verify turn in SQLite
        turns = await self.storage.get_unconsolidated_turns(session_id="claude_session_1")
        self.assertEqual(len(turns), 1)
        self.assertEqual(turns[0].content, "Configure backend to use FastAPI with Python 3.11")

        # 2. Seed memory profile with fact and rule
        fact = Fact(
            entity="Backend",
            attribute="framework",
            value="FastAPI",
            confidence=0.98,
        )
        rule = OperationalRule(
            category="coding_standard",
            rule="Always write async route handlers in FastAPI",
            rationale="Maintains non-blocking I/O performance",
            priority=1,
        )
        profile = MemoryProfile(
            agent_id="test_claude_agent",
            facts=[fact],
            rules=[rule],
        )
        await self.storage.save_memory_profile(profile)

        # 3. Recall memory via MCP tool call
        recall_result = await server.call_tool(
            "remagent_recall",
            {
                "query_context": "FastAPI async",
                "agent_id": "test_claude_agent",
                "db_path": self.db_path,
                "max_tokens": 300,
            },
        )
        self.assertFalse(recall_result.is_error)
        
        # Parse output
        output_text = recall_result.content[0].text
        data = json.loads(output_text)
        self.assertEqual(data["status"], "success")
        self.assertEqual(data["total_active_facts"], 1)
        self.assertEqual(data["total_active_rules"], 1)
        self.assertIn("REMAGENT DETERMINISTIC MEMORY CONTEXT", data["prompt_injection"])
        self.assertIn("Always write async route handlers in FastAPI", data["prompt_injection"])

    async def test_mcp_dream_tool(self):
        server = create_claude_mcp_server(
            name="test_remagent",
            default_db_path=self.db_path,
            default_agent_id="test_claude_agent",
        )

        # Trigger dream when no unconsolidated turns exist -> skipped status
        dream_result = await server.call_tool(
            "remagent_dream",
            {
                "agent_id": "test_claude_agent",
                "db_path": self.db_path,
            },
        )
        self.assertFalse(dream_result.is_error)
        data = json.loads(dream_result.content[0].text)
        self.assertEqual(data["status"], "skipped")

    async def test_mcp_dream_synthesis_failure_surfaces_as_error(self):
        """A failed dream must surface as an MCP tool error (ToolError at the
        framework boundary), never as a success payload."""
        from mcp.server.mcpserver.exceptions import ToolError

        server = create_claude_mcp_server(
            name="test_remagent", default_db_path=self.db_path, default_agent_id="a"
        )
        with mock.patch.object(
            DreamDaemon, "consolidate_now",
            side_effect=DreamSynthesisError("Gemini dream synthesis failed: boom"),
        ):
            with self.assertRaises(ToolError) as ctx:
                await server.call_tool("remagent_dream", {"db_path": self.db_path})
        # Whether ToolError carries the underlying message is mcp-version-
        # dependent (newer versions mask it); the load-bearing invariant is
        # that the failure surfaces as an error and never as a success/
        # up-to-date payload.
        self.assertNotIn("up to date", str(ctx.exception))
        self.assertNotIn("consolidated", str(ctx.exception))

    async def test_mcp_log_rejects_invalid_role(self):
        """Invalid roles must error, not be silently coerced into a logged turn."""
        from mcp.server.mcpserver.exceptions import ToolError

        server = create_claude_mcp_server(
            name="test_remagent", default_db_path=self.db_path, default_agent_id="a"
        )
        with self.assertRaises(ToolError):
            await server.call_tool(
                "remagent_log",
                {"role": "wizard", "content": "should not be stored", "db_path": self.db_path},
            )
        turns = await self.storage.get_unconsolidated_turns()
        self.assertEqual(turns, [], "rejected turn must not be persisted")

    def test_claude_hooks_and_settings_generation(self):
        target_dir = os.path.join(self.temp_dir, "workspace")
        os.makedirs(target_dir, exist_ok=True)

        results = generate_claude_configuration(
            target_dir=target_dir,
            db_path="workspace_memory.db",
            agent_id="dev_claude",
            force=False,
        )

        settings_file = Path(target_dir) / ".claude" / "settings.json"
        session_start_script = Path(target_dir) / ".claude" / "hooks" / "session_start.py"
        prompt_hook = Path(target_dir) / ".claude" / "hooks" / "user_prompt_submit.py"

        self.assertTrue(settings_file.exists())
        self.assertTrue(session_start_script.exists())
        self.assertTrue(prompt_hook.exists())

        # Orphan shell scripts are no longer generated: nothing ever
        # referenced them, and stop.sh implied a paid dream per session.
        self.assertFalse((Path(target_dir) / ".claude" / "hooks" / "session_start.sh").exists())
        self.assertFalse((Path(target_dir) / ".claude" / "hooks" / "stop.sh").exists())

        # Every generated hook script must be valid Python, or it fails
        # silently at runtime the way the old flat-schema config did.
        import ast
        ast.parse(session_start_script.read_text())
        ast.parse(prompt_hook.read_text())

        # Verify executable permissions
        self.assertTrue(os.access(session_start_script, os.X_OK))
        self.assertTrue(os.access(prompt_hook, os.X_OK))

        # The MCP server lives in .mcp.json at the project root. Claude Code
        # ignores `mcpServers` in .claude/settings.json, so it must not be there.
        mcp_file = Path(target_dir) / ".mcp.json"
        self.assertTrue(mcp_file.exists())
        mcp_config = json.loads(mcp_file.read_text())
        server = mcp_config["mcpServers"]["remagent"]
        abs_db = str(Path(target_dir).resolve() / "workspace_memory.db")
        self.assertEqual(server["command"], sys.executable)
        self.assertEqual(
            server["args"],
            ["-m", "remagent.integrations.claude_code", "--db", abs_db, "--agent", "dev_claude"],
        )

        with open(settings_file, "r", encoding="utf-8") as f:
            config = json.load(f)
        self.assertNotIn("mcpServers", config)
        self.assertIn("hooks", config)
        self.assertIn("SessionStart", config["hooks"])
        self.assertIn("UserPromptSubmit", config["hooks"])

        # No Stop -> dream hook: consolidation is a paid LLM call and must not
        # fire at the end of every session.
        self.assertNotIn("Stop", config["hooks"])

        # Claude Code requires matcher-group objects. A flat
        # [{"type": "command", ...}] list parses but never fires — that bug
        # shipped once and produced hooks that silently did nothing.
        for event in ("SessionStart", "UserPromptSubmit"):
            group = config["hooks"][event][0]
            self.assertIn("hooks", group, f"{event} must use the matcher-group shape")
            self.assertNotIn("type", group, f"{event} must not use the flat shape")
            self.assertEqual(group["hooks"][0]["type"], "command")

        # Hook commands must be absolute: hooks do not reliably run from the
        # repository root.
        prompt_cmd = config["hooks"]["UserPromptSubmit"][0]["hooks"][0]["command"]
        start_cmd = config["hooks"]["SessionStart"][0]["hooks"][0]["command"]
        self.assertIn("user_prompt_submit.py", prompt_cmd)
        self.assertIn("session_start.py", start_cmd)
        for cmd in (prompt_cmd, start_cmd):
            self.assertNotIn(" .claude/", cmd, "hook path must not be relative")
            self.assertIn(str(Path(target_dir).resolve()), cmd)

        # .gitignore must cover the memory db and markdown mirror: committing
        # agent memory is opt-in (may contain sensitive session content).
        gitignore = (Path(target_dir) / ".gitignore").read_text()
        self.assertIn("workspace_memory.db*", gitignore)
        self.assertIn("workspace_memory_md/", gitignore)
        self.assertIn("workspace_memory_context.md", gitignore)
        self.assertIn("opt-in", gitignore)

        # Check idempotency (including that the .gitignore block is appended once)
        second_run = generate_claude_configuration(
            target_dir=target_dir, db_path="workspace_memory.db", agent_id="dev_claude", force=False
        )
        for status in second_run.values():
            self.assertIn("skipped", status)
        gitignore_again = (Path(target_dir) / ".gitignore").read_text()
        self.assertEqual(gitignore, gitignore_again, "gitignore block must not duplicate")

    # ------------------------------------------------------------------
    # .mcp.json placement, merging, and one shared absolute database path
    # ------------------------------------------------------------------

    def _workspace(self, name: str) -> Path:
        target = Path(self.temp_dir) / name
        target.mkdir(parents=True, exist_ok=True)
        return target

    def test_mcp_json_keeps_existing_servers_and_keys(self):
        target = self._workspace("merge_ws")
        existing = {
            "mcpServers": {"other": {"command": "other-mcp", "args": ["--x"]}},
            "someOtherKey": {"keep": True},
        }
        (target / ".mcp.json").write_text(json.dumps(existing))

        results = generate_claude_configuration(target_dir=str(target), db_path="m.db")

        config = json.loads((target / ".mcp.json").read_text())
        self.assertEqual(config["mcpServers"]["other"], existing["mcpServers"]["other"])
        self.assertEqual(config["someOtherKey"], {"keep": True})
        self.assertIn("remagent", config["mcpServers"])
        status = results[str(target.resolve() / ".mcp.json")]
        self.assertIn("updated", status)
        self.assertIn("1 other server(s) kept", status)

    def test_mcp_json_existing_remagent_entry_needs_force(self):
        target = self._workspace("force_ws")
        stale = {"mcpServers": {"remagent": {"command": "remagent-mcp", "args": ["--db", "old.db"]},
                                "other": {"command": "other-mcp"}}}
        (target / ".mcp.json").write_text(json.dumps(stale))

        results = generate_claude_configuration(target_dir=str(target), db_path="m.db")
        self.assertIn("use --force", results[str(target.resolve() / ".mcp.json")])
        self.assertEqual(json.loads((target / ".mcp.json").read_text()), stale)

        generate_claude_configuration(target_dir=str(target), db_path="m.db", force=True)
        config = json.loads((target / ".mcp.json").read_text())
        self.assertIn(str(target.resolve() / "m.db"), config["mcpServers"]["remagent"]["args"])
        self.assertEqual(config["mcpServers"]["other"], {"command": "other-mcp"})

    def test_invalid_mcp_json_is_not_clobbered_and_nothing_is_written(self):
        from remagent.integrations.claude_hooks import ClaudeConfigError

        for name, content in (("bad_json_ws", "{not json"), ("bad_shape_ws", '{"mcpServers": []}')):
            target = self._workspace(name)
            (target / ".mcp.json").write_text(content)
            with self.assertRaises(ClaudeConfigError):
                generate_claude_configuration(target_dir=str(target), db_path="m.db")
            self.assertEqual((target / ".mcp.json").read_text(), content)
            self.assertFalse((target / ".claude").exists(), "must fail before writing anything")

    def _db_paths_in_scaffold(self, target: Path):
        """(mcp server db, SessionStart hook db, UserPromptSubmit hook db)."""
        import ast

        args = json.loads((target / ".mcp.json").read_text())["mcpServers"]["remagent"]["args"]
        server_db = args[args.index("--db") + 1]

        start_db = prompt_db = None
        tree = ast.parse((target / ".claude" / "hooks" / "session_start.py").read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "DB":
                start_db = node.value.args[0].value
        tree = ast.parse((target / ".claude" / "hooks" / "user_prompt_submit.py").read_text())
        for node in ast.walk(tree):
            if (isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "add_argument"
                    and node.args[0].value == "--db"):
                prompt_db = node.keywords[0].value.value
        return server_db, start_db, prompt_db

    def test_server_and_hooks_share_one_absolute_db_path(self):
        cases = {
            "rel_ws": ("memory.db", lambda t: str(t.resolve() / "memory.db")),
            "abs_ws": (os.path.join(self.temp_dir, "elsewhere", "brain.db"),
                       lambda t: os.path.join(self.temp_dir, "elsewhere", "brain.db")),
            "home_ws": ("~/.remagent/brain.db",
                        lambda t: os.path.expanduser("~/.remagent/brain.db")),
        }
        for name, (db_arg, expected) in cases.items():
            with self.subTest(db=db_arg):
                target = self._workspace(name)
                # Run from a different directory: a relative --db must resolve
                # against the project root, not wherever the command ran.
                cwd = os.getcwd()
                os.chdir(self.temp_dir)
                try:
                    generate_claude_configuration(target_dir=str(target), db_path=db_arg)
                finally:
                    os.chdir(cwd)
                paths = self._db_paths_in_scaffold(target)
                self.assertEqual(len(set(paths)), 1, f"server and hooks disagree: {paths}")
                self.assertTrue(os.path.isabs(paths[0]))
                self.assertEqual(paths[0], expected(target))

    async def test_hook_and_server_read_and_write_the_same_database(self):
        """End to end: a prompt logged by the hook from another working
        directory lands in the database the .mcp.json server entry names."""
        target = self._workspace("shared_ws")
        generate_claude_configuration(target_dir=str(target), db_path="shared.db")
        server_db = self._db_paths_in_scaffold(target)[0]

        proc = subprocess.run(
            [sys.executable, str(target / ".claude" / "hooks" / "user_prompt_submit.py")],
            input=json.dumps({"prompt": "shared path check", "session_id": "s"}),
            capture_output=True, text=True, timeout=60, cwd=self.temp_dir,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)

        storage = SQLiteStorageAdapter(db_path=server_db)
        await storage.initialize()
        try:
            turns = await storage.get_unconsolidated_turns()
        finally:
            await storage.close()
        self.assertEqual([t.content for t in turns], ["shared path check"])

    # ------------------------------------------------------------------
    # `remagent init-claude` CLI output (honest about what it did)
    # ------------------------------------------------------------------

    def _run_init_claude(self, target: Path, *extra: str, block_mcp: bool = False):
        env = dict(os.environ)
        repo_root = str(Path(__file__).resolve().parent.parent)
        pythonpath = [repo_root]
        if block_mcp:
            # A stub `mcp` package with no server module: the same ImportError
            # a machine without `remagent[claude]` produces.
            stub = Path(self.temp_dir) / "no_mcp_stub"
            (stub / "mcp").mkdir(parents=True, exist_ok=True)
            (stub / "mcp" / "__init__.py").write_text("")
            pythonpath.insert(0, str(stub))
        env["PYTHONPATH"] = os.pathsep.join(pythonpath)
        env.pop("REMAGENT_DB", None)
        env.pop("REMAGENT_AGENT", None)
        return subprocess.run(
            [sys.executable, "-m", "remagent.cli", "init-claude", "--dir", str(target), *extra],
            capture_output=True, text=True, timeout=120, env=env, cwd=self.temp_dir,
        )

    def test_cli_init_claude_reports_mcp_json_and_no_stop_hook(self):
        target = self._workspace("cli_ws")
        proc = self._run_init_claude(target)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertTrue((target / ".mcp.json").exists())
        self.assertIn(".mcp.json", proc.stdout)
        self.assertIn(str(target.resolve() / "remagent_memory.db"), proc.stdout)
        self.assertIn("remagent dream", proc.stdout)
        # No Stop hook is installed, so the output must not claim one.
        self.assertNotIn("Stop hook", proc.stdout)
        self.assertNotIn("Stop", proc.stdout)

    def test_cli_init_claude_without_mcp_fails_and_writes_nothing(self):
        target = self._workspace("no_mcp_ws")
        proc = self._run_init_claude(target, block_mcp=True)
        self.assertEqual(proc.returncode, 1)
        self.assertIn('pip install "remagent[claude]"', proc.stderr)
        self.assertNotIn("now wired", proc.stdout + proc.stderr)
        self.assertNotIn("created", proc.stdout)
        self.assertEqual(list(target.iterdir()), [], "nothing may be scaffolded without mcp")

    def test_cli_init_claude_kept_files_are_not_reported_as_wired(self):
        target = self._workspace("kept_ws")
        self.assertEqual(self._run_init_claude(target).returncode, 0)
        proc = self._run_init_claude(target, "--db", "different.db")
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIn("--force", proc.stdout)
        self.assertNotIn("now wired", proc.stdout)

    # ------------------------------------------------------------------
    # Native Auto Memory / Auto Dream detection (best-effort, honest tiers)
    # ------------------------------------------------------------------

    def test_native_detection_env_disable_wins(self):
        target = os.path.join(self.temp_dir, "ws1")
        os.makedirs(target, exist_ok=True)
        with mock.patch.dict(os.environ, {"CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1"}):
            state, detail = detect_native_auto_memory(target, home=Path(self.temp_dir) / "home")
        self.assertEqual(state, "disabled")
        self.assertIn("CLAUDE_CODE_DISABLE_AUTO_MEMORY", detail)

    def test_native_detection_settings_disable(self):
        target = os.path.join(self.temp_dir, "ws2")
        home = Path(self.temp_dir) / "home2"
        (home / ".claude").mkdir(parents=True)
        (home / ".claude" / "settings.json").write_text('{"autoMemoryEnabled": false}')
        os.makedirs(target, exist_ok=True)
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("CLAUDE_CODE_DISABLE_AUTO_MEMORY", None)
            state, detail = detect_native_auto_memory(target, home=home)
        self.assertEqual(state, "disabled")
        self.assertIn("autoMemoryEnabled", detail)

    def test_native_detection_memory_files_present(self):
        target = os.path.join(self.temp_dir, "ws3")
        os.makedirs(target, exist_ok=True)
        home = Path(self.temp_dir) / "home3"
        import re as _re
        slug = _re.sub(r"[^A-Za-z0-9]", "-", str(Path(target).resolve()))
        mem_dir = home / ".claude" / "projects" / slug / "memory"
        mem_dir.mkdir(parents=True)
        (mem_dir / "MEMORY.md").write_text("# index\n")
        os.environ.pop("CLAUDE_CODE_DISABLE_AUTO_MEMORY", None)
        state, detail = detect_native_auto_memory(target, home=home)
        self.assertEqual(state, "active")
        self.assertIn("memory", detail)

    def test_native_detection_unknown_when_no_signal(self):
        target = os.path.join(self.temp_dir, "ws4")
        os.makedirs(target, exist_ok=True)
        os.environ.pop("CLAUDE_CODE_DISABLE_AUTO_MEMORY", None)
        state, detail = detect_native_auto_memory(target, home=Path(self.temp_dir) / "home4")
        self.assertEqual(state, "unknown")
        self.assertIn("has not written memory files", detail)

    # ------------------------------------------------------------------
    # UserPromptSubmit turn-capture hook (functional, via subprocess)
    # ------------------------------------------------------------------

    def _generate_and_get_prompt_hook(self) -> str:
        target_dir = os.path.join(self.temp_dir, "hookws")
        os.makedirs(target_dir, exist_ok=True)
        generate_claude_configuration(target_dir=target_dir, db_path=self.db_path)
        return os.path.join(target_dir, ".claude", "hooks", "user_prompt_submit.py")

    def _run_prompt_hook(self, hook: str, stdin_text: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, hook, "--db", self.db_path],
            input=stdin_text,
            capture_output=True,
            text=True,
            timeout=60,
        )

    async def test_prompt_hook_logs_prompt_verbatim(self):
        hook = self._generate_and_get_prompt_hook()
        payload = {"prompt": "We use PostgreSQL 16 on Cloud SQL for prod.", "session_id": "sess_42"}
        proc = self._run_prompt_hook(hook, json.dumps(payload))
        self.assertEqual(proc.returncode, 0, msg=f"stderr: {proc.stderr}")

        turns = await self.storage.get_unconsolidated_turns()
        self.assertEqual(len(turns), 1)
        self.assertEqual(turns[0].content, "We use PostgreSQL 16 on Cloud SQL for prod.")
        self.assertEqual(turns[0].session_id, "sess_42")
        self.assertEqual(turns[0].role, "user")

    async def test_prompt_hook_empty_prompt_is_noop(self):
        hook = self._generate_and_get_prompt_hook()
        proc = self._run_prompt_hook(hook, json.dumps({"prompt": "   "}))
        self.assertEqual(proc.returncode, 0)
        self.assertEqual(await self.storage.get_unconsolidated_turns(), [])

    async def test_prompt_hook_invalid_json_exits_one_and_persists_nothing(self):
        hook = self._generate_and_get_prompt_hook()
        proc = self._run_prompt_hook(hook, "this is not json")
        self.assertEqual(proc.returncode, 1, "failure must be non-zero but never 2 (would block the prompt)")
        self.assertIn("remagent hook", proc.stderr)
        self.assertEqual(await self.storage.get_unconsolidated_turns(), [])


if __name__ == "__main__":
    unittest.main()
