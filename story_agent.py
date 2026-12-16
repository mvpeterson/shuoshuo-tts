#!/usr/bin/env python3
"""Generate a Chinese story with a local LLM (Ollama) using only the
learner's vocabulary, then read it aloud with tts.py.

Workflow:
  1. Load the vocab markdown (default: data/my-chinese-vocab.md)
  2. Ask the LLM for a story of exactly N sentences (default 100)
     written ONLY with words from that vocabulary plus the official
     HSK-1 word list (data/hsk1.txt) — no HSK-2 or above
  3. Save the story as .md
  4. Synthesize audio via tts.synth (default voice: zh-CN-YunyangNeural)

Configuration (env vars or flags):
  OLLAMA_SERVER_URL  default http://localhost:11434
  OLLAMA_MODEL       default qwen3.8:27b

Examples:
  uv run python story_agent.py
  uv run python story_agent.py --sentences 50 --topic "a day with friends"
  uv run python story_agent.py --no-audio
  OLLAMA_SERVER_URL=http://127.0.0.1:11434 OLLAMA_MODEL=qwen3.8:27b \
      uv run python story_agent.py -o story.md -a story.mp3
"""

import argparse
import asyncio
import os
import re
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dialog_agent
import tts

DEFAULT_SENTENCES = 100
DEFAULT_VOICE = "zh-CN-YunyangNeural"
OUT_DIR = Path(__file__).resolve().parent / "output"
MAX_TRIES = 3
OOV_TOLERANCE = 0.03  # max share of story characters outside the vocab list (3%)

CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")

# HSK-1 word list (data/hsk1.txt — the union of the two official HSK
# level-1 lists, 2.0 and 3.0) — allowed in addition to the learner's
# vocabulary file. SINGLE SOURCE OF TRUTH: it drives the OOV checker below
# AND is injected into the prompts, so the model's contract and our
# validation can't drift apart. HSK-2 and above are NOT allowed.
HSK1_PATH = Path(__file__).resolve().parent / "data" / "hsk1.txt"


def load_hsk1(path: Path = HSK1_PATH) -> list[str]:
    """Official HSK-1 words, in file order ('#' comments and blanks skipped)."""
    words: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        for w in re.findall(r"[\u4e00-\u9fff\u3400-\u4dbf]+", line):
            if w not in words:
                words.append(w)
    return words


HSK1_WORDS = load_hsk1()
HSK1_SET = set(HSK1_WORDS)
HSK1_SPACED = " ".join(HSK1_WORDS)

SYSTEM_PROMPT = f"""\
You write simple, fluent Chinese stories for an HSK 1-2 learner.
Output ONLY the story text, in Chinese, one sentence per line — no
headings, no translations, no speaker tags, no code fences, no commentary.

Rules:
- Start every new sentence on a new line.
- Use ONLY the Chinese words and phrases from the provided vocabulary list.
  The other language text in the list is glosses only — never output it.
- In addition to the vocabulary list you may use ONLY words from the
  official HSK-1 word list (provided below). HSK-2 and everything above it
  is forbidden.
- Every other Chinese word is forbidden — including common words that are
  NOT in the list. If a word you want is not in the list, find another way to say it.
- Keep every sentence short — roughly one clause.
- Connect the sentences into a coherent story with a beginning, middle and end.
- End every sentence with 。 (use ！ for exclamations, ？ for questions).
"""

CHUNK_PROMPT = """\
{opening}

Write EXACTLY {n} sentences that fit this story.

The learner's vocabulary (Chinese items with glosses) —
you may use these words:
{vocab}

Official HSK-1 words — also allowed:
{hsk1}

The vocabulary list and the HSK-1 list are the ONLY Chinese words you may
use — nothing from HSK-2 or above.

Before writing each sentence, check that every word in it is from the vocab
list or the HSK-1 list. If you cannot say something with those words, drop
that idea — never invent words outside them.

Write these {n} sentences now.
"""


SPEAKER_TAG = re.compile(r"^\s*\*{0,2}Speaker-\d+\s*[^:：]*[:：]\s*", re.I)


def extract_story(raw: str) -> str:
    """Keep only story prose from the model output
    (strip code fences, headings, and any speaker tags)."""
    lines = []
    for line in raw.splitlines():
        line = SPEAKER_TAG.sub("", line.strip()).strip()
        if not line or line.startswith("```") or line.startswith("#"):
            continue
        lines.append(line)
    return "\n".join(lines).strip()


def count_sentences(text: str) -> int:
    parts = re.split(r"[。！？!?…]+", text)
    return sum(1 for p in parts if p.strip())


def format_story_lines(story: str) -> str:
    """Put every sentence on its own line (end punctuation stays with it).
    Quote fragments that the split leaves behind (e.g. a lone closing quote
    after 。/？, or one drifting onto the start of the next sentence) are
    glued back onto the sentence they belong to."""
    sentences: list[str] = []
    for part in re.split(r"(?<=[。！？!?…])", story):
        part = part.strip()
        if not part:
            continue
        if not CJK_RE.search(part):
            if sentences:  # pure punctuation/quote fragment
                sentences[-1] += part
            continue
        m = re.match(r"[”'’]+", part)
        if m and sentences:  # a closing quote at the start belongs to the previous sentence
            sentences[-1] += part[:m.end()]
            part = part[m.end():].strip()
        if part:
            sentences.append(part)
    return "\n".join(sentences)


def vocab_items(vocab_text: str) -> set[str]:
    """All Chinese items from the vocab file (maximal CJK runs)."""
    return set(re.findall(r"[\u4e00-\u9fff\u3400-\u4dbf]+", vocab_text))


def find_oov(story: str, allowed: set[str]) -> tuple[list[str], int]:
    """Greedy longest-match scan of the story against the allowed word set.

    Returns (oov_words, oov_chars): out-of-list word chunks in order of first
    appearance, and the total number of uncovered CJK characters.
    """
    max_len = max(len(w) for w in allowed) if allowed else 1
    oov_words: list[str] = []
    oov_chars = 0
    i, n = 0, len(story)
    while i < n:
        if not CJK_RE.match(story[i]):
            i += 1
            continue
        matched_len = 0
        for L in range(min(max_len, n - i), 0, -1):
            if story[i:i + L] in allowed:
                matched_len = L
                break
        if matched_len:
            i += matched_len
            continue
        # Uncovered chunk: run until the next position an allowed item starts at.
        j = i
        while j < n and CJK_RE.match(story[j]):
            if any(story[j:j + L] in allowed for L in range(min(max_len, n - j), 0, -1)):
                break
            j += 1
        word = story[i:j]
        oov_chars += len(word)
        if word and word not in oov_words:
            oov_words.append(word)
        i = j
    return oov_words, oov_chars


def oov_ratio(story: str, allowed: set[str]) -> float:
    _, oov_chars = find_oov(story, allowed)
    cjk_total = len(CJK_RE.findall(story))
    return oov_chars / cjk_total if cjk_total else 0.0


CHUNK_SIZE = 20  # sentences per generation call — the model follows the strict
                 # vocab constraint far better on short tasks, and the OOV
                 # repair pass converges much faster on them

def generate_story(server: str, model: str, vocab: str, allowed: set[str],
                   topic: str, n: int, temperature: float, think: bool = False) -> str:
    """Generate n sentences as a sequence of short chunks (each count-gated
    and vocab-repaired), continuing from the previous chunk's ending.
    The final chunk absorbs the count drift and closes the story."""
    parts: list[str] = []
    used = 0
    while used < n:
        target = max(5, min(CHUNK_SIZE, n - used))
        is_last = used + CHUNK_SIZE >= n
        part = generate_chunk(server, model, vocab, allowed, topic, target,
                              temperature, think,
                              "\n".join(parts[-1].split("\n")[-2:]) if parts else "",
                              ending=is_last)
        cnt = count_sentences(part)
        if cnt == 0:
            print("  chunk produced no text; stopping", file=sys.stderr)
            break
        parts.append(part)
        used += cnt
    if not parts:
        raise SystemExit("The model produced no usable story text.")
    story = "\n".join(parts)
    print(f"  total: {count_sentences(story)} sentences, "
          f"{oov_ratio(story, allowed):.1%} out-of-list", file=sys.stderr)
    return story


def generate_chunk(server: str, model: str, vocab: str, allowed: set[str],
                   topic: str, target: int, temperature: float, think: bool,
                   tail: str, ending: bool) -> str:
    """One short story chunk: count-gated generation, then OOV repair."""
    tolerance = max(2, target // 10)
    hint = ""
    best_key, best = None, None
    for attempt in range(1, MAX_TRIES + 1):
        opening = (f"Continue this story (it ended with: {tail}) — "
                   "same characters, same situation." if tail
                   else f"Topic: {topic}. Start the story.")
        if ending:
            opening += " This is the END of the story — close it with a final sentence."
        prompt = CHUNK_PROMPT.format(opening=opening, n=target, vocab=vocab,
                                     hsk1=HSK1_SPACED)
        if hint:
            prompt += "\n" + hint
        raw = dialog_agent.call_ollama(server, model, prompt, temperature,
                                       system=SYSTEM_PROMPT, think=think)
        story = extract_story(raw)
        if not story:
            print(f"  chunk attempt {attempt}: empty output", file=sys.stderr)
            continue
        count = count_sentences(story)
        diff = abs(target - count)
        oov_words, _ = find_oov(story, allowed)
        ratio = oov_ratio(story, allowed)
        if best_key is None or (diff, ratio) < best_key:
            best_key, best = (diff, ratio), story
        if diff <= tolerance:
            if diff:
                print(f"  (chunk: {count} sentences, wanted {target})", file=sys.stderr)
            break
        print(f"  chunk attempt {attempt}: {count} sentences (wanted {target}), "
              f"{ratio:.1%} OOV ({', '.join(oov_words[:8])})", file=sys.stderr)
        hint = (f"CORRECTION: your chunk had {count} sentences — write EXACTLY {target}; "
                "avoid words not in the list: " + "、".join(oov_words[:10]))
    if best is None:
        raise SystemExit("The model produced no usable story text.")
    if best_key[0] > tolerance:
        print(f"warning: chunk never hit the count; best attempt "
              f"({count_sentences(best)} sentences)", file=sys.stderr)
    return repair_oov(server, model, vocab, allowed, best)


REPAIR_SYSTEM = f"""\
You rewrite Chinese sentences for an HSK 1-2 learner.
Output ONLY the rewritten sentences — one per line, in the same order,
no numbers, no explanations, no commentary.

Rules:
- Use ONLY the Chinese words and phrases from the provided vocabulary list.
- In addition, you may use ONLY the official HSK-1 words (provided below).
  HSK-2 and everything above it is forbidden.
- Keep the meaning and the one-clause length of each original sentence.
- If a detail cannot be expressed with those words, drop that detail.
"""

REPAIR_USER = """\
Vocabulary:
{vocab}

Official HSK-1 words — also allowed:
{hsk1}

How to rewrite (examples — 公交车, 香, 摸, 头 are NOT allowed;
出租车 and 好吃 are HSK-1; 打车, 早, 晚饭 are in the vocab list):
- 我坐公交车去学校。 → 我坐出租车去学校。
- 面条很香。 → 面条很好吃。
- 李娜摸狗的头。 → 李娜看小狗。
This is just an example, those words could be presented in the user's vocab list.

Rewrite each of the following sentences so it uses only vocab-list or HSK-1
words (keep the meaning; drop what cannot be said):
{sentences}
"""

MAX_REPAIR_ROUNDS = 4
NUM_PREFIX = re.compile(r"^\d+\s*[.、)．]\s*")


def parse_rewrites(raw: str, expected: int) -> list[str]:
    """Extract the rewritten lines, dropping numbers/tags/empty lines."""
    lines = []
    for line in raw.splitlines():
        line = NUM_PREFIX.sub("", SPEAKER_TAG.sub("", line.strip())).strip()
        if not line or line.startswith("```") or line.startswith("#"):
            continue
        lines.append(line)
    return lines[:expected]


def repair_oov(server: str, model: str, vocab: str, allowed: set[str],
               story: str) -> str:
    """Rewrite only the sentences containing out-of-list words until the story's
    OOV share is within OOV_TOLERANCE (or MAX_REPAIR_ROUNDS rounds pass).
    Sentence count is preserved: replacements are one-to-one."""
    sentences = [s for s in format_story_lines(story).split("\n") if s.strip()]
    for rnd in range(1, MAX_REPAIR_ROUNDS + 1):
        ratio = oov_ratio("\n".join(sentences), allowed)
        bad_idx = [i for i, s in enumerate(sentences) if find_oov(s, allowed)[1] > 0]
        if not bad_idx or ratio <= OOV_TOLERANCE:
            print(f"  vocab check: {ratio:.1%} of characters outside the list",
                  file=sys.stderr)
            return "\n".join(sentences)
        words: list[str] = []
        for i in bad_idx:
            for w in find_oov(sentences[i], allowed)[0]:
                if w not in words:
                    words.append(w)
        print(f"  vocab repair {rnd}/{MAX_REPAIR_ROUNDS}: {len(bad_idx)} sentences "
              f"out-of-list ({ratio:.1%}): {', '.join(words[:12])}", file=sys.stderr)
        numbered = "\n".join(f"{k}. {sentences[i]}" for k, i in enumerate(bad_idx, 1))
        prompt = REPAIR_USER.format(vocab=vocab, hsk1=HSK1_SPACED, sentences=numbered)
        raw = dialog_agent.call_ollama(server, model, prompt, 0.3,
                                       system=REPAIR_SYSTEM, think=False)
        rewrites = parse_rewrites(raw, len(bad_idx))
        if not rewrites:
            print("  repair returned no usable lines; stopping repair", file=sys.stderr)
            return "\n".join(sentences)
        for pos, idx in enumerate(bad_idx):
            if rewrites[pos].strip():
                sentences[idx] = rewrites[pos].strip()
    ratio = oov_ratio("\n".join(sentences), allowed)
    print(f"  vocab check: {ratio:.1%} of characters outside the list "
          f"(after {MAX_REPAIR_ROUNDS} repair rounds)", file=sys.stderr)
    return "\n".join(sentences)


def main() -> None:
    sys.argv = [sys.argv[0], *tts._fix_negative_values(sys.argv[1:])]
    parser = argparse.ArgumentParser(description="LLM story from your vocabulary → mp3")
    parser.add_argument("--vocab", default="data/my-chinese-vocab.md",
                        help="Vocabulary markdown file (default: data/my-chinese-vocab.md)")
    parser.add_argument("--sentences", type=int, default=DEFAULT_SENTENCES,
                        help=f"Number of sentences in the story (default: {DEFAULT_SENTENCES})")
    parser.add_argument("--topic", default=None, help="Topic hint (e.g. 'a day with friends')")
    parser.add_argument("--model", default=os.environ.get("OLLAMA_MODEL", dialog_agent.DEFAULT_MODEL))
    parser.add_argument("--server", default=os.environ.get("OLLAMA_SERVER_URL", dialog_agent.DEFAULT_SERVER))
    parser.add_argument("--temperature", type=float, default=0.5,
                        help="Sampling temperature (default: 0.5 — lower is more "
                             "compliant with the strict vocab constraint)")
    parser.add_argument("--think", action="store_true",
                        help="Enable the model's thinking mode (default: off — "
                             "thinking burns the output budget and can return no content)")
    parser.add_argument("-o", "--out", default=None, help="Story .md output path")
    parser.add_argument("-a", "--audio", default=None, help="Audio .mp3 output path")
    parser.add_argument("--no-audio", action="store_true", help="Skip audio synthesis")
    parser.add_argument("--voice", default=DEFAULT_VOICE,
                        help=f"Voice (default: {DEFAULT_VOICE}) or a short name like 'xiaoxiao'")
    parser.add_argument("--rate", default="-20%", help="Speaking rate, e.g. +10%% or -20%% (default: -20%%)")
    parser.add_argument("--volume", default="+0%", help="Volume, e.g. +10%% or -20%%")
    parser.add_argument("--pitch", default="+0Hz", help="Pitch, e.g. +10Hz or -5Hz")
    args = parser.parse_args()

    if args.sentences < 1:
        raise SystemExit("--sentences must be >= 1")

    vocab_path = Path(args.vocab)
    if not vocab_path.is_file():
        raise SystemExit(f"Vocab file not found: {vocab_path}")
    vocab = vocab_path.read_text(encoding="utf-8").strip()
    if not vocab:
        raise SystemExit(f"Vocab file is empty: {vocab_path}")

    topic = args.topic or "any everyday situation"
    if not HSK1_WORDS:
        raise SystemExit(f"HSK-1 list missing or empty: {HSK1_PATH}")
    allowed = vocab_items(vocab) | HSK1_SET
    print(f"Asking {args.model} @ {args.server} for a {args.sentences}-sentence story ...",
          file=sys.stderr)
    story = generate_story(args.server, args.model, vocab, allowed, topic,
                           args.sentences, args.temperature, think=args.think)
    story = format_story_lines(story)
    oov_words, _ = find_oov(story, allowed)
    ratio = oov_ratio(story, allowed)
    print(f"Story ready: {count_sentences(story)} sentences, {len(story)} characters "
          f"({ratio:.1%} out-of-list)", file=sys.stderr)

    out_md = Path(args.out) if args.out else \
        OUT_DIR / f"story_generated_{datetime.now():%Y%m%d_%H%M%S}.md"
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(story + "\n", encoding="utf-8")
    print(f"Story saved: {out_md}", file=sys.stderr)

    if args.no_audio:
        return

    # ---- synthesize with tts.py machinery ----
    voice = tts.POPULAR_VOICES.get(args.voice.lower(), args.voice)
    audio = Path(args.audio) if args.audio else out_md.with_suffix(".mp3")
    if audio.exists():
        audio.unlink()
    asyncio.run(tts.synth(story, voice, audio, args.rate, args.volume, args.pitch))


if __name__ == "__main__":
    main()
