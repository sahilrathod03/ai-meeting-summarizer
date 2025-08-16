AI Meeting Summarizer
================================

Quick start
- Ensure Python 3.11+.
- Create `.env` with `GEMINI_API_KEY=...` (Google Gemini / Google GenAI key).
- Install deps and run:

```bash
uv sync
uv run python main.py
```

What it does
- Paste a transcript, provide an instruction, click Generate Summary.
- Edit the summary.
- Enter recipients and click Create Email Draft Link to open your email client with a prefilled draft.

Notes
- Uses `google-genai` with model `gemini-2.0-flash`.
- UI built with Gradio.
