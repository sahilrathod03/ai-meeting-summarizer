import os
from datetime import datetime
import gradio as gr

from .env import load_env_file
from .service import SummaryService, SummaryRequest
from .model import GeminiClient


def create_app() -> gr.Blocks:
    load_env_file()

    MODEL_OPTIONS = {
        "Gemini 2.0 Flash": "gemini-2.0-flash",
        "Gemini 2.5 Flash": "gemini-2.5-flash",
        "Gemini 2.5 Flash Lite": "gemini-2.5-flash-lite",
        "Gemini 2.5 Pro": "gemini-2.5-pro",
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

    def generate(
        transcript: str,
        instruction: str,
        api_key: str | None,
        model_label: str | None,
        history: list[dict] | None,
    ) -> tuple[str, list[dict]]:
        req = SummaryRequest(
            transcript=transcript or "",
            instruction=instruction or "Summarize the key points in bullet points.",
        )
        model_id = MODEL_OPTIONS.get(model_label or "", "gemini-2.5-flash")
        client = GeminiClient(api_key=api_key or None, model=model_id)
        service = SummaryService(client)
        result = service.generate_summary(req)

        # Append to history
        new_history = list(history or [])
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        new_history.append(
            {
                "timestamp": ts,
                "model_id": model_id,
                "model_label": model_label or "Gemini 2.5 Flash",
                "instruction": instruction or "",
                "transcript": transcript or "",
                "summary": result or "",
            }
        )
        return result, new_history

    with gr.Blocks(title="AI Meeting Summarizer") as demo:
        api_key_state = gr.State(value=os.getenv("GEMINI_API_KEY"))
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
                    label="Model",
                    choices=list(MODEL_OPTIONS.keys()),
                    value="Gemini 2.5 Flash",
                )

                with gr.Row():
                    generate_btn = gr.Button("Generate Summary")
                    clear_btn = gr.Button("Clear")

                summary = gr.Textbox(label="Generated Summary (editable)", lines=15)

                def do_clear():
                    return gr.update(value=""), gr.update(value=""), gr.update(value="")

                def read_file(file_obj):
                    if not file_obj:
                        return gr.update()
                    try:
                        with open(file_obj.name, "r", encoding="utf-8") as f:
                            return gr.update(value=f.read())
                    except Exception:
                        return gr.update()

                upload.change(fn=read_file, inputs=upload, outputs=transcript)

                generate_btn.click(
                    fn=generate,
                    inputs=[
                        transcript,
                        instruction,
                        api_key_state,
                        model_dropdown,
                        history_state,
                    ],
                    outputs=[summary, history_state],
                )
                clear_btn.click(
                    fn=do_clear, inputs=None, outputs=[transcript, instruction, summary]
                )

                gr.Markdown("Enter recipient emails to share via your email client.")
                recipients = gr.Textbox(label="Recipient Emails (comma-separated)")

                def make_mailto(recipients_value: str, summary_value: str):
                    recips = ",".join(
                        [
                            r.strip()
                            for r in (recipients_value or "").split(",")
                            if r.strip()
                        ]
                    )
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
                            e["timestamp"], e["model_label"], e["instruction"]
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
                        return gr.update(), gr.update(), gr.update(), gr.update()
                    labels = [
                        _format_label(
                            e["timestamp"], e["model_label"], e["instruction"]
                        )
                        for e in (history or [])
                    ]
                    try:
                        idx = labels.index(label)
                    except ValueError:
                        return gr.update(), gr.update(), gr.update(), gr.update()
                    e = history[idx]
                    return (
                        gr.update(value=e.get("transcript", "")),
                        gr.update(value=e.get("instruction", "")),
                        gr.update(value=e.get("summary", "")),
                        gr.update(selected=0),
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
                    outputs=[transcript, instruction, summary, tabs],
                )

            with gr.Tab("Settings"):
                gr.Markdown(
                    "## Settings\nConfigure your Gemini API key for this session."
                )
                with gr.Row():
                    api_key_tb = gr.Textbox(
                        label="Gemini API Key",
                        placeholder="Enter GEMINI_API_KEY",
                        type="password",
                        value=os.getenv("GEMINI_API_KEY", ""),
                    )
                    show_key = gr.Checkbox(label="Show", value=False)
                save_status = gr.Markdown(visible=False)
                save_btn = gr.Button("Save Key")

                def toggle_visibility(show: bool, current: str):
                    return gr.update(
                        type=("text" if show else "password"), value=current
                    )

                def save_key(k: str):
                    if k:
                        os.environ["GEMINI_API_KEY"] = k
                    else:
                        os.environ.pop("GEMINI_API_KEY", None)
                    # Update state and show status
                    msg = "Key saved ✅" if k else "Key cleared"
                    return k or None, gr.update(value=msg, visible=True)

                show_key.change(
                    fn=toggle_visibility,
                    inputs=[show_key, api_key_tb],
                    outputs=api_key_tb,
                )
                save_btn.click(
                    fn=save_key,
                    inputs=[api_key_tb],
                    outputs=[api_key_state, save_status],
                )

    return demo
