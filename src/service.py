from dataclasses import dataclass

from .model import SummaryClient


@dataclass
class SummaryRequest:
    transcript: str
    instruction: str


class SummaryService:
    def __init__(self, client: SummaryClient):
        self.client = client

    def generate_summary(self, req: SummaryRequest) -> str:
        transcript = (req.transcript or "").strip()
        instruction = (req.instruction or "").strip()
        if not transcript or not instruction:
            return ""
        return self.client.summarize(transcript, instruction)
