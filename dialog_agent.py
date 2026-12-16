#!/usr/bin/env python3
"""Generate a Chinese dialog with a local LLM (Ollama) from the learner's
vocabulary list, then synthesize it into an mp3 with dialog_tts.py.

Workflow:
  1. Load the vocab markdown (default: my-chinese-vocab.md)
  2. Ask the LLM for a conversational 2-speaker dialog based on it
  3. Save the dialog as .md (Speaker-N (description): text format)
  4. Synthesize audio via dialog_tts (reusing its parsing + voice assignment)

Configuration (env vars or flags):
  OLLAMA_SERVER_URL  default http://localhost:11434
  OLLAMA_MODEL       default qwen3.8:27b

Examples:
  uv run python dialog_agent.py
  uv run python dialog_agent.py --topic "at school" -o dialog_shop.md
  uv run python dialog_agent.py --no-audio
  OLLAMA_SERVER_URL=http://127.0.0.1:11434 OLLAMA_MODEL=qwen3.8:27b \
      uv run python dialog_agent.py
"""

import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dialog_tts

DEFAULT_SERVER = "http://localhost:11434"
DEFAULT_MODEL = "qwen3.8:27b"
OUT_DIR = Path(__file__).resolve().parent / "output"

SPEAKER_LINE = re.compile(r"^Speaker-[12]\s*\([^)]*\)\s*[:：]\s*\S")

SYSTEM_PROMPT = """\
You write natural, spoken-style Chinese dialogs for an HSK 1-2 learner.
Output ONLY the dialog lines, each exactly in this format:

Speaker-1 (adult male): 你好！
Speaker-2 (young female): 你好！

Rules:
- Exactly two speakers; keep the same description for each across all lines.
- 12 lines total, short conversational turns (one clause per line).
- Use as many words/phrases from the provided vocabulary as fit naturally.
- Keep grammar and vocabulary at HSK 1-2 level.
- No stage directions, no translations, no headings, no code fences, no commentary.
"""

USER_PROMPT = """\
Topic / situation: {topic}

The learner's vocabulary (Chinese items with Russian notes):
{vocab}

Write the dialog now.
"""


def call_ollama(server: str, model: str, prompt: str,
                temperature: float = 0.8, timeout: int = 300,
                system: str | None = None, think: bool | None = None) -> str:
    """Single non-streaming chat completion via the Ollama HTTP API.

    `think` (Ollama >= 0.12.6, Qwen3 family): pass False to disable the
    model's thinking mode — its thinking tokens otherwise eat the output
    budget and can leave `content` empty. None sends no such key.
    """
    payload = json.dumps({
        "model": model,
        "messages": [
            {"role": "system", "content": system or SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "stream": False,
        "options": {"temperature": temperature},
    })
    if think is not None:
        payload = json.dumps(json.loads(payload) | {"think": think})
    req = urllib.request.Request(
        f"{server.rstrip('/')}/api/chat",
        data=payload.encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as e:
        raise SystemExit(f"Cannot reach Ollama at {server}: {e}") from e

    msg = data.get("message", {})
    content = (msg.get("content") or "").strip()
    thinking = (msg.get("thinking") or "").strip()
    if not content:
        if thinking:
            # Model spent its whole turn thinking (e.g. think mode on a
            # token-limited context) and never answered. Retry once without it.
            if think is not False:
                print("thinking consumed the whole response; "
                      "retrying with think=false ...", file=sys.stderr)
                return call_ollama(server=server, model=model, prompt=prompt,
                                   temperature=temperature, timeout=timeout,
                                   system=system, think=False)
            raise SystemExit(
                f"Ollama returned only thinking, no content "
                f"({len(thinking)} thinking chars). Try a larger context "
                f"(OLLAMA_CONTEXT_LENGTH) or a smaller --sentences count.")
        raise SystemExit(f"Ollama returned no content: {data!r}")
    return content


def extract_dialog(raw: str) -> list[str]:
    """Keep only well-formed speaker lines from the model output."""
    lines = []
    for line in raw.splitlines():
        line = line.strip()
        if SPEAKER_LINE.match(line):
            lines.append(line)
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description="LLM-generated dialog → mp3")
    parser.add_argument("--vocab", default="my-chinese-vocab.md",
                        help="Vocabulary markdown file (default: my-chinese-vocab.md)")
    parser.add_argument("--topic", default=None,
                        help="Situation hint for the dialog (e.g. 'at a noodle shop')")
    parser.add_argument("--model", default=os.environ.get("OLLAMA_MODEL", DEFAULT_MODEL))
    parser.add_argument("--server", default=os.environ.get("OLLAMA_SERVER_URL", DEFAULT_SERVER))
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("-o", "--out", default=None, help="Dialog .md output path")
    parser.add_argument("-a", "--audio", default=None, help="Audio .mp3 output path")
    parser.add_argument("--no-audio", action="store_true", help="Skip audio synthesis")
    parser.add_argument("--map", action="append", default=[], metavar="NAME=VOICE",
                        help='Force a voice: --map "Speaker-1=zh-CN-YunyangNeural"')
    args = parser.parse_args()

    vocab_path = Path(args.vocab)
    if not vocab_path.is_file():
        raise SystemExit(f"Vocab file not found: {vocab_path}")
    vocab = vocab_path.read_text(encoding="utf-8").strip()

    topic = args.topic or "any everyday situation"
    prompt = USER_PROMPT.format(topic=topic, vocab=vocab)

    print(f"Asking {args.model} @ {args.server} ...", file=sys.stderr)
    raw = call_ollama(args.server, args.model, prompt, args.temperature)

    lines = extract_dialog(raw)
    if len(lines) < 4:
        print("Model output had too few valid dialog lines. Raw output:", file=sys.stderr)
        print(raw, file=sys.stderr)
        raise SystemExit(1)

    out_md = Path(args.out) if args.out else \
        OUT_DIR / f"dialog_generated_{datetime.now():%Y%m%d_%H%M%S}.md"
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Dialog saved: {out_md} ({len(lines)} lines)", file=sys.stderr)

    if args.no_audio:
        return

    # ---- synthesize with dialog_tts machinery ----
    overrides: dict[str, str] = {}
    for item in args.map:
        if "=" not in item:
            raise SystemExit(f'--map expects NAME=VOICE, got: {item!r}')
        name, voice = item.split("=", 1)
        overrides[name.strip()] = voice.strip()

    speakers = dialog_tts.parse_dialog(out_md.read_text(encoding="utf-8"))
    plan = dialog_tts.build_plan(speakers, overrides)

    print("Voice plan:", file=sys.stderr)
    for name, desc, voice, _ in {p[0]: p for p in plan}.values():
        print(f"  {name:<12} ({desc or '—':<16}) → {voice}", file=sys.stderr)

    import asyncio
    audio = Path(args.audio) if args.audio else out_md.with_suffix(".mp3")
    if audio.exists():
        audio.unlink()
    asyncio.run(dialog_tts.synthesize(plan, audio))


if __name__ == "__main__":
    main()
