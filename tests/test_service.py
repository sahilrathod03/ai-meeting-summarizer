import unittest
from unittest.mock import Mock

from src.model import GeminiClient
from src.service import SummaryRequest, SummaryService


class SummaryServiceTests(unittest.TestCase):
    def test_empty_transcript_is_rejected_before_api_call(self):
        client = Mock(spec=GeminiClient)
        service = SummaryService(client)

        result = service.generate_summary(
            SummaryRequest(transcript="  ", instruction="Summarize")
        )

        self.assertEqual(result, "")
        client.summarize.assert_not_called()

    def test_request_is_forwarded_to_client(self):
        client = Mock(spec=GeminiClient)
        client.summarize.return_value = "Summary"
        service = SummaryService(client)
        request = SummaryRequest(
            transcript="Alice: Test",
            instruction="List action items",
        )

        result = service.generate_summary(request)

        self.assertEqual(result, "Summary")
        client.summarize.assert_called_once_with(
            "Alice: Test",
            "List action items",
        )


if __name__ == "__main__":
    unittest.main()
