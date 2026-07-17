import unittest

from baham.llm import normalize_json_action, parse_json_action


class JsonActionNormalizationTest(unittest.TestCase):
    def test_nested_action_object(self):
        raw = (
            '{"thought":"list","action":{"tool_name":"list_files",'
            '"args":{"path":"src/baham"}}}'
        )
        action = parse_json_action(raw)
        self.assertEqual(action["action"], "list_files")
        self.assertEqual(action["args"], {"path": "src/baham"})

    def test_tool_name_alias(self):
        action = normalize_json_action(
            {"thought": "read", "tool_name": "read_file", "args": {"path": "README.md"}}
        )
        self.assertEqual(action["action"], "read_file")

    def test_finalize_alias_maps_to_finish(self):
        action = normalize_json_action(
            {"thought": "done", "action": "finalize", "final_answer": "ok"}
        )
        self.assertEqual(action["action"], "finish")


if __name__ == "__main__":
    unittest.main()
