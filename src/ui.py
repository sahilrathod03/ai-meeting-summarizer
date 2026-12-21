import os
from datetime import datetime
from uuid import uuid4

import gradio as gr

from .env import load_env_file
from .model import DEFAULT_MODELS, create_summary_client
from .service import SummaryRequest, SummaryService

LOCAL_MODELS = {
    "Qwen 2.5 7B (recommended)": "qwen2.5:7b",
    "Qwen 2.5 3B (lighter)": "qwen2.5:3b",
    "Gemma 3 4B": "gemma3:4b",
}


def _resolve_local_model(selection: str | None) -> str:
    if not selection:
        return DEFAULT_MODELS["local"]
    return LOCAL_MODELS.get(selection, selection)


def create_app() -> gr.Blocks:
    load_env_file()

    CLOUD_PROVIDERS = {
        "Gemini": "gemini",
        "OpenAI": "openai",
        "Anthropic Claude": "anthropic",
    }
    CLOUD_MODELS = {
        "gemini": [
            "gemini-2.5-flash",
            "gemini-2.5-flash-lite",
            "gemini-2.5-pro",
        ],
        "openai": ["gpt-4o-mini", "gpt-4.1-mini", "gpt-4.1"],
        "anthropic": [
            "claude-3-5-haiku-latest",
            "claude-3-7-sonnet-latest",
            "claude-sonnet-4-20250514",
        ],
    }

    def _format_label(ts: str, model_label: str, instruction: str) -> str:
        instr = (instruction or "").strip().replace("\n", " ")
        if len(instr) > 60:
            instr = instr[:57] + "..."
        return f"{ts} • {model_label} • {instr}"

    def _history_to_table(history: list[dict]) -> list[list[str]]:
        rows: list[list[str]] = []
        for e in history:
            instr = (e.get("instruction", "") or "").strip().replace("\n", " ")
            summ = (e.get("summary", "") or "").strip().replace("\n", " ")
            if len(instr) > 60:
                instr = instr[:57] + "..."
            if len(summ) > 100:
                summ = summ[:97] + "..."
            rows.append([e.get("timestamp", ""), e.get("model_label", ""), instr, summ])
        return rows

    def generate_local(
        transcript: str,
        instruction: str,
        local_model: str | None,
        history: list[dict] | None,
    ) -> tuple[str, list[dict], dict]:
        transcript = (transcript or "").strip()
        instruction = (instruction or "").strip()
        if not transcript:
            raise gr.Error("Paste or upload a transcript before generating a summary.")
        if not instruction:
            instruction = "Summarize the key points in bullet points."

        req = SummaryRequest(
            transcript=transcript,
            instruction=instruction,
        )
        model_id = _resolve_local_model(local_model)
        client = create_summary_client("local", model=model_id)
        service = SummaryService(client)
        try:
            result = service.generate_summary(req)
        except (RuntimeError, TimeoutError) as exc:
            raise gr.Error(
                f"Could not generate a local summary. Check that Ollama is running "
                f"and that '{model_id}' is downloaded. Details: {exc}"
            ) from exc
        if not result.strip():
            raise gr.Error("The local model returned an empty summary.")

        new_history = _append_history(
            history,
            provider_label="Ollama (local)",
            model_id=model_id,
            instruction=instruction,
            transcript=transcript,
            summary=result,
        )
        return result, new_history, gr.update(visible=True)

    def improve_with_cloud(
        transcript: str,
        instruction: str,
        provider_label: str | None,
        model_id: str | None,
        api_key: str | None,
        history: list[dict] | None,
    ) -> tuple[str, list[dict], dict]:
        provider_label = provider_label or ""
        provider = CLOUD_PROVIDERS.get(provider_label)
        if not provider:
            raise gr.Error("Select a supported cloud provider.")
        if not transcript or not transcript.strip():
            raise gr.Error("Paste or upload a transcript before regenerating.")

        env_key = {
            "gemini": "GEMINI_API_KEY",
            "openai": "OPENAI_API_KEY",
            "anthropic": "ANTHROPIC_API_KEY",
        }[provider]
        if not (api_key or "").strip() and not os.getenv(env_key):
            raise gr.Error(
                f"Enter your {provider_label} API key or configure {env_key} in .env."
            )

        req = SummaryRequest(
            transcript=transcript.strip(),
            instruction=(instruction or "").strip()
            or "Summarize the key points in bullet points.",
        )
        try:
            client = create_summary_client(
                provider,
                api_key=(api_key or "").strip() or None,
                model=model_id or DEFAULT_MODELS[provider],
            )
            result = SummaryService(client).generate_summary(req)
        except (RuntimeError, TimeoutError) as exc:
            raise gr.Error(f"Could not generate with {provider_label}: {exc}") from exc
        if not result.strip():
            raise gr.Error(f"{provider_label} returned an empty summary.")

        new_history = _append_history(
            history,
            provider_label=provider_label,
            model_id=model_id or DEFAULT_MODELS[provider],
            instruction=req.instruction,
            transcript=req.transcript,
            summary=result,
        )
        return result, new_history, gr.update(value="")

    def _append_history(
        history: list[dict] | None,
        provider_label: str,
        model_id: str,
        instruction: str,
        transcript: str,
        summary: str,
    ) -> list[dict]:
        new_history = list(history or [])
        new_history.append(
            {
                "id": str(uuid4()),
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f"),
                "model_id": model_id,
                "model_label": f"{provider_label} · {model_id}",
                "instruction": instruction,
                "transcript": transcript,
                "summary": summary,
            }
        )
        return new_history

    def update_cloud_provider(provider_label: str) -> tuple[dict, dict]:
        provider = CLOUD_PROVIDERS[provider_label]
        return (
            gr.update(
                choices=CLOUD_MODELS[provider],
                value=DEFAULT_MODELS[provider],
            ),
            gr.update(
                value="",
                placeholder=f"Your {provider_label} API key (or leave blank to use .env)",
            ),
        )

    with gr.Blocks(title="AI Meeting Summarizer") as demo:
        history_state = gr.State(value=[])

        with gr.Tabs() as tabs:
            with gr.Tab("Summarize"):
                gr.Markdown("# AI-powered meeting notes summarizer")

                with gr.Row():
                    transcript = gr.Textbox(
                        label="Transcript (paste text)",
                        placeholder="Paste meeting transcript or notes here...",
                        lines=15,
                    )
                    upload = gr.File(
                        label="Or upload .txt transcript",
                        file_types=[".txt"],
                        file_count="single",
                    )
                instruction = gr.Textbox(
                    label="Instruction",
                    placeholder="e.g., Summarize in bullet points for executives or Highlight only action items",
                    lines=3,
                    value="Summarize in bullet points for executives",
                )

                model_dropdown = gr.Dropdown(
                    label="Local model (runs on your computer)",
                    choices=list(LOCAL_MODELS.items()),
                    value=DEFAULT_MODELS["local"],
                    allow_custom_value=True,
                )

                with gr.Row():
                    generate_btn = gr.Button(
                        "Generate Local Summary",
                        variant="primary",
                    )
                    clear_btn = gr.Button("Clear")

                summary = gr.Textbox(label="Generated Summary (editable)", lines=15)
                with gr.Group(visible=False) as cloud_panel:
                    gr.Markdown(
                        "### Not satisfied? Try a cloud model\n"
                        "The transcript will be sent to the provider you choose. "
                        "Use your own API key; it is not saved by this app."
                    )
                    cloud_provider = gr.Dropdown(
                        label="Cloud provider",
                        choices=list(CLOUD_PROVIDERS.keys()),
                        value="Gemini",
                    )
                    cloud_model = gr.Dropdown(
                        label="Cloud model",
                        choices=CLOUD_MODELS["gemini"],
                        value=DEFAULT_MODELS["gemini"],
                        allow_custom_value=True,
                    )
                    cloud_api_key = gr.Textbox(
                        label="API key",
                        placeholder="Your Gemini API key (or leave blank to use .env)",
                        type="password",
                    )
                    cloud_generate_btn = gr.Button("Regenerate with Cloud Model")

                def do_clear():
                    return (
                        gr.update(value=""),
                        gr.update(value="Summarize in bullet points for executives"),
                        gr.update(value=""),
                        gr.update(visible=False),
                        gr.update(value=""),
                    )

                def read_file(file_obj):
                    if not file_obj:
                        return gr.update()
                    try:
                        with open(file_obj.name, "r", encoding="utf-8") as f:
                            return gr.update(value=f.read())
                    except (OSError, UnicodeDecodeError) as exc:
                        raise gr.Error(f"Could not read transcript: {exc}") from exc

                upload.change(fn=read_file, inputs=upload, outputs=transcript)

                generate_btn.click(
                    fn=generate_local,
                    inputs=[
                        transcript,
                        instruction,
                        model_dropdown,
                        history_state,
                    ],
                    outputs=[summary, history_state, cloud_panel],
                )
                cloud_provider.change(
                    fn=update_cloud_provider,
                    inputs=cloud_provider,
                    outputs=[cloud_model, cloud_api_key],
                )
                cloud_generate_btn.click(
                    fn=improve_with_cloud,
                    inputs=[
                        transcript,
                        instruction,
                        cloud_provider,
                        cloud_model,
                        cloud_api_key,
                        history_state,
                    ],
                    outputs=[summary, history_state, cloud_api_key],
                )
                clear_btn.click(
                    fn=do_clear,
                    inputs=None,
                    outputs=[
                        transcript,
                        instruction,
                        summary,
                        cloud_panel,
                        cloud_api_key,
                    ],
                )

                gr.Markdown("Enter recipient emails to share via your email client.")
                recipients = gr.Textbox(label="Recipient Emails (comma-separated)")

                def make_mailto(recipients_value: str, summary_value: str):
                    import re

                    recips = ",".join(
                        [
                            r.strip()
                            for r in (recipients_value or "").split(",")
                            if r.strip()
                        ]
                    )
                    valid_recips = [
                        r
                        for r in recips.split(",")
                        if re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", r)
                    ]
                    if len(valid_recips) != len([r for r in recips.split(",") if r]):
                        return ""
                    subject = "AI Meeting Summary"
                    body = summary_value or "(Summary will appear here)"
                    from urllib.parse import quote

                    mailto = f"mailto:{quote(recips)}?subject={quote(subject)}&body={quote(body)}"
                    return mailto

                mailto_link = gr.HTML(visible=False)

                def show_mailto_link(recipients_value: str, summary_value: str):
                    url = make_mailto(recipients_value, summary_value)
                    if (
                        not url
                        or url
                        == "mailto:?subject=AI Meeting Summary&body=%28Summary%20will%20appear%20here%29"
                    ):
                        return gr.update(value="", visible=False)
                    return gr.update(
                        value=f'<a href="{url}">Open email draft</a>', visible=True
                    )

                share_btn = gr.Button("Create Email Draft Link")
                share_btn.click(
                    fn=show_mailto_link,
                    inputs=[recipients, summary],
                    outputs=mailto_link,
                )

            with gr.Tab("Previous Summaries"):
                gr.Markdown("## Previous Summaries")
                history_selector = gr.Dropdown(label="Entries", choices=[], value=None)
                history_table = gr.Dataframe(
                    headers=["When", "Model", "Instruction", "Summary"],
                    interactive=False,
                    wrap=True,
                    value=[],
                )
                selected_preview = gr.Textbox(
                    label="Selected Summary (read-only)", lines=12, interactive=False
                )
                load_btn = gr.Button("Load into Summarize")

                def on_history_state_change(history: list[dict]):
                    history = history or []
                    labels = [
                        _format_label(
                            e.get("timestamp", ""),
                            e.get("model_label", ""),
                            e.get("instruction", ""),
                        )
                        for e in history
                    ]
                    table = _history_to_table(history)
                    # Auto-select latest and show its summary
                    latest_summary = history[-1]["summary"] if history else ""
                    return (
                        gr.update(
                            choices=labels, value=(labels[-1] if labels else None)
                        ),
                        gr.update(value=table),
                        gr.update(value=latest_summary),
                    )

                def on_select(label: str | None, history: list[dict]):
                    if not label:
                        return gr.update(value="")
                    history = history or []
                    # Parse timestamp from label: "{ts} • ..."
                    ts = label.split(" • ", 1)[0]
                    for e in history:
                        if e.get("timestamp") == ts:
                            return gr.update(value=e.get("summary", ""))
                    return gr.update(value="")

                def load_selected(label: str | None, history: list[dict]):
                    if not label:
                        return (
                            gr.update(),
                            gr.update(),
                            gr.update(),
                            gr.update(),
                            gr.update(),
                        )
                    labels = [
                        _format_label(
                            e.get("timestamp", ""),
                            e.get("model_label", ""),
                            e.get("instruction", ""),
                        )
                        for e in (history or [])
                    ]
                    try:
                        idx = labels.index(label)
                    except ValueError:
                        return (
                            gr.update(),
                            gr.update(),
                            gr.update(),
                            gr.update(),
                            gr.update(),
                        )
                    e = history[idx]
                    return (
                        gr.update(value=e.get("transcript", "")),
                        gr.update(value=e.get("instruction", "")),
                        gr.update(value=e.get("summary", "")),
                        gr.update(selected=0),
                        gr.update(visible=True),
                    )

                history_state.change(
                    fn=on_history_state_change,
                    inputs=history_state,
                    outputs=[history_selector, history_table, selected_preview],
                )
                history_selector.change(
                    fn=on_select,
                    inputs=[history_selector, history_state],
                    outputs=selected_preview,
                )
                load_btn.click(
                    fn=load_selected,
                    inputs=[history_selector, history_state],
                    outputs=[transcript, instruction, summary, tabs, cloud_panel],
                )

            with gr.Tab("Settings"):
                gr.Markdown(
                    "## Model setup\n"
                    "The default summarizer runs locally with Ollama. Install Ollama, "
                    "then download a model with `ollama pull qwen2.5:7b`. The optional "
                    "cloud retry sends the transcript to the provider you select. "
                    "Cloud API keys are used for that request and are not written to "
                    "the app's environment or saved to disk. You can also configure "
                    "GEMINI_API_KEY, OPENAI_API_KEY, or ANTHROPIC_API_KEY in `.env`."
                )

    return demo
