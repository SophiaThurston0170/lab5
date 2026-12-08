# === Standard Library ===
import os
import re
import json
import base64
import mimetypes
from pathlib import Path

# === Third-Party ===
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image  # (kept if you need it elsewhere)
from dotenv import load_dotenv
from openai import OpenAI
from anthropic import Anthropic
from html import escape

# === Env & Clients ===
load_dotenv()
anthropic_api_key = os.getenv("ANTHROPIC_API_KEY")

# MODIFIED: removed the DeepLearning.AI-internal proxy (it only exists in the hosted notebooks)
anthropic_client = Anthropic(api_key=anthropic_api_key) if anthropic_api_key else Anthropic()

# MODIFIED: free LLM providers. Each offers an OpenAI-compatible Chat Completions API.
# Write model names as "provider:model", e.g. "gemini:gemini-3.5-flash" or
# "groq:openai/gpt-oss-120b". A name without a prefix (e.g. "gpt-4o-mini") goes to OpenAI.
PROVIDERS = {
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/", "GEMINI_API_KEY"),
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    "openai": (None, "OPENAI_API_KEY"),
}
# Used when a free model stays overloaded (503) or out of quota (429) after retrying
FALLBACK_MODEL = os.getenv("FALLBACK_MODEL", "gemini:gemini-3.1-flash-lite")
CALL_LOG = []  # one entry per attempt: model, text/vision, seconds, success
_clients = {}


def get_client(model: str):
    """Return (client, model_id) for a "provider:model" name."""
    provider, model_id = model.split(":", 1) if model.split(":", 1)[0] in PROVIDERS else ("openai", model)
    if provider not in _clients:
        base_url, key_var = PROVIDERS[provider]
        if not os.getenv(key_var):
            raise RuntimeError(f"Set {key_var} in your .env to use '{provider}' models.")
        _clients[provider] = OpenAI(base_url=base_url, api_key=os.getenv(key_var))
    return _clients[provider], model_id


def chat_completion(model: str, content, kind: str = "text", retries: int = 3, allow_fallback: bool = True) -> str:
    """Call a model through Chat Completions. On 429/503/connection errors, wait 15/30/45 s
    and retry, then switch to FALLBACK_MODEL if the model is still unavailable."""
    import time
    from openai import RateLimitError, InternalServerError, APIConnectionError, APITimeoutError
    client, model_id = get_client(model)
    for attempt in range(retries + 1):
        t0 = time.time()
        try:
            print(f"   [{kind}] {model}")
            resp = client.chat.completions.create(model=model_id, messages=[{"role": "user", "content": content}])
            CALL_LOG.append({"model": model, "kind": kind, "seconds": round(time.time() - t0, 1), "ok": True})
            return (resp.choices[0].message.content or "").strip()
        except (RateLimitError, InternalServerError, APIConnectionError, APITimeoutError) as e:
            CALL_LOG.append({"model": model, "kind": kind, "seconds": round(time.time() - t0, 1), "ok": False})
            if attempt == retries:
                if allow_fallback and FALLBACK_MODEL and model != FALLBACK_MODEL:
                    print(f"   {model} still unavailable -> using fallback {FALLBACK_MODEL}")
                    return chat_completion(FALLBACK_MODEL, content, kind, retries=1, allow_fallback=False)
                raise
            code = getattr(e, "status_code", None) or type(e).__name__
            print(f"   error {code} - waiting {15 * (attempt + 1)}s and retrying ({attempt + 1}/{retries})")
            time.sleep(15 * (attempt + 1))


def get_response(model: str, prompt: str) -> str:
    if "claude" in model.lower() or "anthropic" in model.lower():
        # Anthropic Claude format
        message = anthropic_client.messages.create(
            model=model,
            max_tokens=1000,
            messages=[{"role": "user", "content": [{"type": "text", "text": prompt}]}],
        )
        return message.content[0].text

    else:
        # MODIFIED: all other models use Chat Completions, which the free providers support
        return chat_completion(model, prompt, kind="text")
    
# === Data Loading ===
def load_and_prepare_data(csv_path: str) -> pd.DataFrame:
    """Load CSV and derive date parts commonly used in charts."""
    df = pd.read_csv(csv_path)
    # Be tolerant if 'date' exists
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df["quarter"] = df["date"].dt.quarter
        df["month"] = df["date"].dt.month
        df["year"] = df["date"].dt.year
    return df

# === Helpers ===
def make_schema_text(df: pd.DataFrame) -> str:
    """Return a human-readable schema from a DataFrame."""
    return "\n".join(f"- {c}: {dt}" for c, dt in df.dtypes.items())

def ensure_execute_python_tags(text: str) -> str:
    """Normalize code to be wrapped in <execute_python>...</execute_python>."""
    text = text.strip()
    # Strip ```python fences if present
    text = re.sub(r"^```(?:python)?\s*|\s*```$", "", text).strip()
    if "<execute_python>" not in text:
        text = f"<execute_python>\n{text}\n</execute_python>"
    return text

def encode_image_b64(path: str) -> tuple[str, str]:
    """Return (media_type, base64_str) for an image file path."""
    mime, _ = mimetypes.guess_type(path)
    media_type = mime or "image/png"
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")
    return media_type, b64


import base64
from IPython.display import HTML, display
import pandas as pd
from typing import Any

def print_html(content: Any, title: str | None = None, is_image: bool = False):
    """
    Pretty-print inside a styled card.
    - If is_image=True and content is a string: treat as image path/URL and render <img>.
    - If content is a pandas DataFrame/Series: render as an HTML table.
    - Otherwise (strings/others): show as code/text in <pre><code>.
    """
    try:
        from html import escape as _escape
    except ImportError:
        _escape = lambda x: x

    def image_to_base64(image_path: str) -> str:
        with open(image_path, "rb") as img_file:
            return base64.b64encode(img_file.read()).decode("utf-8")

    # Render content
    if is_image and isinstance(content, str):
        b64 = image_to_base64(content)
        rendered = f'<img src="data:image/png;base64,{b64}" alt="Image" style="max-width:100%; height:auto; border-radius:8px;">'
    elif isinstance(content, pd.DataFrame):
        rendered = content.to_html(classes="pretty-table", index=False, border=0, escape=False)
    elif isinstance(content, pd.Series):
        rendered = content.to_frame().to_html(classes="pretty-table", border=0, escape=False)
    elif isinstance(content, str):
        rendered = f"<pre><code>{_escape(content)}</code></pre>"
    else:
        rendered = f"<pre><code>{_escape(str(content))}</code></pre>"

    css = """
    <style>
    .pretty-card{
      font-family: ui-sans-serif, system-ui;
      border: 2px solid transparent;
      border-radius: 14px;
      padding: 14px 16px;
      margin: 10px 0;
      background: linear-gradient(#fff, #fff) padding-box,
                  linear-gradient(135deg, #3b82f6, #9333ea) border-box;
      color: #111;
      box-shadow: 0 4px 12px rgba(0,0,0,.08);
    }
    .pretty-title{
      font-weight:700;
      margin-bottom:8px;
      font-size:14px;
      color:#111;
    }
    /* 🔒 Only affects INSIDE the card */
    .pretty-card pre, 
    .pretty-card code {
      background: #f3f4f6;
      color: #111;
      padding: 8px;
      border-radius: 8px;
      display: block;
      overflow-x: auto;
      font-size: 13px;
      white-space: pre-wrap;
    }
    .pretty-card img { max-width: 100%; height: auto; border-radius: 8px; }
    .pretty-card table.pretty-table {
      border-collapse: collapse;
      width: 100%;
      font-size: 13px;
      color: #111;
    }
    .pretty-card table.pretty-table th, 
    .pretty-card table.pretty-table td {
      border: 1px solid #e5e7eb;
      padding: 6px 8px;
      text-align: left;
    }
    .pretty-card table.pretty-table th { background: #f9fafb; font-weight: 600; }
    </style>
    """

    title_html = f'<div class="pretty-title">{title}</div>' if title else ""
    card = f'<div class="pretty-card">{title_html}{rendered}</div>'
    display(HTML(css + card))

    

    
def image_anthropic_call(model_name: str, prompt: str, media_type: str, b64: str) -> str:
    """
    Call Anthropic Claude (messages.create) with text+image and return *all* text blocks concatenated.
    Adds a system message to enforce strict JSON output.
    """
    msg = anthropic_client.messages.create(
        model=model_name,
        max_tokens=2000,
        temperature=0,
        system=(
            "You are a careful assistant. Respond with a single valid JSON object only. "
            "Do not include markdown, code fences, or commentary outside JSON."
        ),
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image", "source": {"type": "base64", "media_type": media_type, "data": b64}},
            ],
        }],
    )

    # Anthropic returns a list of content blocks; collect all text
    parts = []
    for block in (msg.content or []):
        if getattr(block, "type", None) == "text":
            parts.append(block.text)
    return "".join(parts).strip()


def image_openai_call(model_name: str, prompt: str, media_type: str, b64: str) -> str:
    data_url = f"data:{media_type};base64,{b64}"
    # MODIFIED: Chat Completions format (text + image_url) instead of the Responses API
    content = [
        {"type": "text", "text": prompt},
        {"type": "image_url", "image_url": {"url": data_url}},
    ]
    return chat_completion(model_name, content, kind="vision")

# === Safe execution of LLM-generated code ===
import traceback as _traceback


def extract_code(text: str) -> str:
    """Return the code inside <execute_python>...</execute_python> (or the raw text if no tags)."""
    m = re.search(r"<execute_python>([\s\S]*?)</execute_python>", text)
    code = m.group(1) if m else text
    code = re.sub(r"^```(?:python)?\s*|\s*```$", "", code.strip()).strip()
    return code


def run_generated_code(code: str, df: pd.DataFrame, model: str = "gpt-4o-mini", max_retries: int = 1) -> str:
    """
    Execute LLM-generated plotting code with a fresh namespace containing `df`.
    If it raises, send the code + traceback back to the model, ask for a corrected
    version and retry (at most `max_retries` times). Returns the code that finally ran.
    Never raises: on repeated failure it prints the error and returns the last code.
    """
    code = extract_code(code)
    for attempt in range(max_retries + 1):
        try:
            exec(code, {"df": df})
            return code
        except Exception:
            tb = _traceback.format_exc()
            if attempt == max_retries:
                print_html(tb, title="❌ Generated code failed after retries")
                return code
            print_html(tb, title=f"⚠️ Generated code failed (attempt {attempt + 1}); asking the model to fix it")
            fix_prompt = f"""
The following Python/matplotlib code raised an error when executed.
Fix the code so it runs without errors and produces the same chart.

Rules:
- Keep the same intent, title, labels and output path.
- Do NOT use ax.bar_label / plt.bar_label; if value labels are needed use ax.text with f-strings.
- Only use plain format strings like f"{{v:,.0f}}" (no spaces inside format specifiers).
- Use pandas/matplotlib only. Assume df already exists. Do not call plt.show(); call plt.close() at the end.
- Return ONLY the corrected code wrapped in <execute_python></execute_python> tags, no prose.

Error:
{tb}

Code:
{code}
"""
            code = extract_code(get_response(model, fix_prompt))
