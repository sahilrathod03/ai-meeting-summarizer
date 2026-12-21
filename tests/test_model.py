import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from src.model import (
    AnthropicClient,
    GeminiClient,
    OpenAIClient,
    create_summary_client,
)


class ModelClientTests(unittest.TestCase):
    @patch("src.model._post_json")
    def test_local_client_sends_summary_request_to_ollama(self, post_json):
        post_json.return_value = {"message": {"content": "Local summary"}}
        client = create_summary_client("local", model="qwen2.5:7b")

        result = client.summarize("Meeting transcript", "List action items")

        self.assertEqual(result, "Local summary")
        post_json.assert_called_once()
        url, payload = post_json.call_args.args
        self.assertEqual(url, "http://127.0.0.1:11434/api/chat")
        self.assertEqual(payload["model"], "qwen2.5:7b")
        self.assertEqual(payload["stream"], False)
        self.assertIn("Meeting transcript", payload["messages"][1]["content"])

    @patch("src.model._post_json")
    def test_openai_client_uses_the_supplied_api_key(self, post_json):
        post_json.return_value = {
            "choices": [{"message": {"content": "Cloud summary"}}]
        }
        client = OpenAIClient(api_key="user-key", model="gpt-4o-mini")

        result = client.summarize("Meeting transcript", "Summarize")

        self.assertEqual(result, "Cloud summary")
        headers = post_json.call_args.args[2]
        self.assertEqual(headers["Authorization"], "Bearer user-key")

    def test_gemini_client_uses_configured_api_key(self):
        client = GeminiClient(api_key="user-key")
        client.client = Mock()
        client.client.models.generate_content.return_value = SimpleNamespace(
            text="Gemini summary"
        )

        result = client.summarize("Meeting transcript", "Summarize")

        self.assertEqual(result, "Gemini summary")
        client.client.models.generate_content.assert_called_once()

    def test_cloud_client_requires_an_api_key(self):
        with patch.dict("os.environ", {"ANTHROPIC_API_KEY": ""}):
            client = AnthropicClient(api_key="")
            with self.assertRaisesRegex(RuntimeError, "Enter an Anthropic API key"):
                client.summarize("Meeting transcript", "Summarize")

    @patch("src.model._post_json")
    def test_anthropic_client_uses_messages_api(self, post_json):
        post_json.return_value = {
            "content": [{"type": "text", "text": "Claude summary"}]
        }
        client = AnthropicClient(api_key="user-key")

        result = client.summarize("Meeting transcript", "Summarize")

        self.assertEqual(result, "Claude summary")
        url, payload, headers = post_json.call_args.args
        self.assertEqual(url, "https://api.anthropic.com/v1/messages")
        self.assertEqual(headers["x-api-key"], "user-key")
        self.assertEqual(payload["messages"][0]["role"], "user")

    def test_unknown_provider_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unsupported model provider"):
            create_summary_client("unknown")


if __name__ == "__main__":
    unittest.main()
