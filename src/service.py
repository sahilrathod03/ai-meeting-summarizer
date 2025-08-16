from dataclasses import dataclass

from .model import GeminiClient


@dataclass
class SummaryRequest:
    transcript: str
    instruction: str


class SummaryService:
    def __init__(self, client: GeminiClient | None = None):
        self.client = client or GeminiClient()

    def generate_summary(self, req: SummaryRequest) -> str:
        return self.client.summarize(req.transcript, req.instruction)
