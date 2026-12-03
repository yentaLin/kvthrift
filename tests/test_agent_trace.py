"""Agent workload helpers (benchmarks/pressure/agent_trace.py): no model or dataset needed."""

import unittest

from benchmarks.pressure import agent_trace as at


class FakeTokenizer:
    """One token per character; the chat template is role tags around each message."""

    def apply_chat_template(self, msgs, add_generation_prompt=True, tokenize=True):
        text = "".join(f"<{m['role']}>{m['content']}</>" for m in msgs) + ("<assistant>" if add_generation_prompt else "")
        return [ord(ch) for ch in text]

    def encode(self, text, add_special_tokens=False):
        return [ord(ch) for ch in text]


TRAJ = [{"role": "system", "system_prompt": "SYS", "text": None},
        {"role": "user", "text": "issue"},
        {"role": "ai", "text": "look\n```\nopen a.py\n```"},
        {"role": "user", "text": "file"},
        {"role": "ai", "text": "test\n```\npytest -q\n```"},
        {"role": "user", "text": "ok"},
        {"role": "ai", "text": "done\n```\nsubmit\n```"}]


class TestAgentTrace(unittest.TestCase):
    def test_command_of(self):
        self.assertEqual(at.command_of("x\n```\nsearch_dir foo\n```"), "search_dir")
        self.assertEqual(at.command_of("no block"), "<none>")
        self.assertEqual(at.command_of("```bash\npython reproduce.py\n```"), "python")

    def test_tool_delay_is_fixed_per_step_and_classed(self):
        a = at.tool_delay("pytest", 1, "swe:x", 3)
        self.assertEqual(a, at.tool_delay("pytest", 1, "swe:x", 3))     # same in every run
        self.assertNotEqual(a, at.tool_delay("pytest", 2, "swe:x", 3))  # differs by seed
        self.assertEqual(at.tool_delay("submit", 1, "swe:x", 3), 0.0)
        self.assertGreater(at.tool_delay("pytest", 1, "swe:x", 3), at.tool_delay("open", 1, "swe:x", 3))
        for s in range(50):
            self.assertTrue(at.TOOL_MIN_S <= at.tool_delay("edit", s, "a", 0) <= at.TOOL_MAX_S)

    def test_build_steps_extend_each_other(self):
        prompts, replies, cmds = at.build(FakeTokenizer(), TRAJ)
        self.assertEqual(len(prompts), 3)
        for p, q in zip(prompts, prompts[1:]):
            self.assertEqual(q[:len(p)], p)
        self.assertEqual(cmds, ["open", "pytest", "submit"])
        self.assertEqual(replies[0], len(TRAJ[2]["text"]))


if __name__ == "__main__":
    unittest.main()
