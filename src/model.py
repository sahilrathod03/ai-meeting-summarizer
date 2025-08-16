import os
from typing import Optional

from google import genai
from google.genai import types as genai_types

DEFAULT_MODEL = "gemini-2.5-flash"


class GeminiClient:
    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None):
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        self.model = model or os.getenv("GEMINI_MODEL", DEFAULT_MODEL)
        self.client: Optional[genai.Client] = None

    def summarize(self, transcript: str, instruction: str) -> str:
        if not transcript.strip():
            return ""

        system_prompt = (
            "You are an assistant that generates clear, structured meeting summaries. "
            "Follow the user's instruction precisely, keep it concise, and prefer bullets."
        )

        # Construct the prompt by combining instruction and transcript
        user_prompt = (
            f"Instruction:\n{instruction.strip()}\n\n"
            f"Transcript:\n{transcript.strip()}\n\n"
            "Return only the summary."
        )

        # Initialize client on first use
        if self.client is None:
            api_key = self.api_key or os.getenv("GEMINI_API_KEY")
            if not api_key:
                raise RuntimeError(
                    "GEMINI_API_KEY not set. Create a .env with GEMINI_API_KEY=YOUR_KEY or export it."
                )
            self.client = genai.Client(api_key=api_key)

        response = self.client.models.generate_content(
            model=self.model,
            contents=[
                genai_types.Content(
                    role="user", parts=[genai_types.Part.from_text(text=user_prompt)]
                )
            ],
            config=genai_types.GenerateContentConfig(
                temperature=0.2,
                top_p=0.9,
                max_output_tokens=1024,
                system_instruction=system_prompt,
            ),
        )

        text = response.text or ""
        return text.strip()
