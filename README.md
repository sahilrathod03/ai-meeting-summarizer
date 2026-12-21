AI Meeting Summarizer
================================

Quick start
- Ensure Python 3.11+.
- Install [Ollama](https://ollama.com/download) and download the default local model:

```powershell
ollama pull qwen2.5:7b
```

- Install deps and run:

```bash
uv sync
uv run python app.py
```

What it does
- Paste a transcript, provide an instruction, and generate a summary locally with Ollama.
- If you want another result, choose Gemini, OpenAI, or Anthropic Claude and provide your API key. The transcript is sent to that provider only after you choose the cloud retry.
- Edit the summary.
- Enter recipients and click Create Email Draft Link to open your email client with a prefilled draft.

Notes
- Ollama runs the default `qwen2.5:7b` model on your computer. Other local models can be selected in the app after downloading them with `ollama pull`.
- Cloud API keys entered in the app are not saved to disk. Alternatively, configure `GEMINI_API_KEY`, `OPENAI_API_KEY`, or `ANTHROPIC_API_KEY` in a project-root `.env` file.
- Cloud model IDs can be changed in the model selector if provider offerings change.
- UI built with Gradio.
