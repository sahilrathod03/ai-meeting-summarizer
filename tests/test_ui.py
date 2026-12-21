import unittest

from src.ui import _resolve_local_model


class LocalModelSelectionTests(unittest.TestCase):
    def test_display_label_resolves_to_ollama_model_id(self):
        self.assertEqual(
            _resolve_local_model("Qwen 2.5 7B (recommended)"),
            "qwen2.5:7b",
        )

    def test_custom_model_id_is_preserved(self):
        self.assertEqual(
            _resolve_local_model("my-local-model:latest"),
            "my-local-model:latest",
        )

    def test_empty_selection_uses_default_model_id(self):
        self.assertEqual(_resolve_local_model(None), "qwen2.5:7b")


if __name__ == "__main__":
    unittest.main()
