#!/usr/bin/env python3
"""Multi-speaker Chinese text-to-speech for dialogs written in Markdown.

Reads a dialog file where each speaker is tagged like:

    Speaker-1 (adult male): 你好，我是老张。
    Speaker-2 (young female): 你好，我叫小红！

or tag on its own line with the text on the following lines:

    Speaker-1 (adult male)
    你好，我是老张。

Speaker tags may be bold or heading-style (`**Speaker-1 (adult male)**: ...`).
The text in parentheses is used to pick a fitting voice:

    female:       the tag contains "female"
    male:         the tag contains "male"
    age hints:    "young" / "elder", otherwise adult

Different speakers always get different voices (same-gender speakers are
cycled through the available voices). You can override any assignment with
--map (repeatable), e.g. `--map "Speaker-2=zh-CN-XiaoyiNeural"`.

Examples:
    python dialog_tts.py dialog.md
    python dialog_tts.py dialog.md -o dialog.mp3
    python dialog_tts.py dialog.md --dry-run              # show voice plan only
    python dialog_tts.py dialog.md --map "Speaker-1=zh-CN-YunyangNeural"
    python dialog_tts.py dialog.md --rate -15%            # slower speech
"""

import argparse
import asyncio
import re
import sys
import tempfile
from pathlib import Path

import edge_tts

# ---------------------------------------------------------------- voices ---
XIAOXIAO = "zh-CN-XiaoxiaoNeural"     # 女 · 温暖自然
XIAOYI = "zh-CN-XiaoyiNeural"         # 女 · 活泼
XIAOXUAN = "zh-CN-XiaoxuanNeural"     # 女 · 新闻播报
YUNJIAN = "zh-CN-YunjianNeural"       # 男 · 沉稳
YUNXI = "zh-CN-YunxiNeural"           # 男 · 阳光
YUNXIA = "zh-CN-YunxiaNeural"         # 男 · 新闻
YUNYANG = "zh-CN-YunyangNeural"       # 男 · 纪录片
# Note: Xiaomeng / Xiaoshuang / Xiaochen no longer respond on the edge-tts
# endpoint (connection closed before audio), so they are not in the pools.

FEMALE_WORDS = ("female",)
MALE_WORDS = ("male",)
YOUNG_WORDS = ("young",)
ELDER_WORDS = ("elder",)

# Pools ordered by best fit; later entries are the fallbacks.
# Defaults: female → Xiaoxiao, male → Yunyang.
VOICE_POOLS = {
    "young_female": [XIAOXIAO, XIAOYI, XIAOXUAN],
    "elder_female": [XIAOXUAN, XIAOXIAO, XIAOYI],
    "female": [XIAOXIAO, XIAOYI, XIAOXUAN],
    "young_male": [YUNYANG, YUNXI, YUNJIAN, YUNXIA],
    "elder_male": [YUNYANG, YUNXIA, YUNJIAN],
    "male": [YUNYANG, YUNJIAN, YUNXIA, YUNXI],
    "unknown": [XIAOXIAO, YUNYANG, XIAOYI, YUNXI, XIAOXUAN, YUNJIAN],
}


def choose_voice(desc: str, taken: set[str]) -> str:
    """Pick a voice matching the gender/age description, never already used."""
    d = desc.lower()
    female = any(w in d for w in FEMALE_WORDS)
    male = any(w in d for w in MALE_WORDS)
    young = any(w in d for w in YOUNG_WORDS)
    elder = any(w in d for w in ELDER_WORDS)

    if young:
        key = "young_female" if female else "young_male" if male else "unknown"
    elif elder:
        key = "elder_female" if female else "elder_male" if male else "unknown"
    elif female:
        key = "female"
    elif male:
        key = "male"
    else:
        key = "unknown"

    pool = VOICE_POOLS[key]
    # Fall back to other pools of the same gender, then everything.
    for extra in VOICE_POOLS.values():
        for v in extra:
            if v not in pool:
                pool.append(v)

    for i, voice in enumerate(pool):
        if voice not in taken:
            taken.add(voice)
            return voice
    # All taken (many speakers): cycle the pool.
    taken.add(pool[0])
    return pool[0]


# --------------------------------------------------------------- parsing ---
SPEAKER_RE = re.compile(
    r"^\s*(?:#{1,6}\s*)?(?:>\s*)?"
    r"(?P<stars>\*{0,2})"
    r"(?P<name>[A-Za-z][A-Za-z0-9_-]*)"
    r"(?:\s*\((?P<desc>[^)]*)\))?"
    r"(?P=stars)"
    r"\s*(?P<colon>[:：])?\s*"
    r"(?P<rest>.*)$"
)
SKIP_RE = re.compile(r"^\s*(?:```|~~~|\|?---|[-*+]\s|\d+\.\s)")


def parse_dialog(text: str) -> list[tuple[str, str, str]]:
    """Return a list of (speaker, description, utterance) tuples in order."""
    speakers: list[tuple[str, str, str]] = []
    current: tuple[str, str] | None = None  # (name, desc) awaiting its text

    def flush(name: str, desc: str, lines: list[str]) -> None:
        utterance = " ".join(l.strip() for l in lines).strip()
        if utterance:
            speakers.append((name, desc, utterance))

    for raw in text.splitlines():
        line = raw.strip()
        if not line or SKIP_RE.match(line):
            continue

        m = SPEAKER_RE.match(line)
        is_speaker = False
        if m and m.group("name"):
            name, desc, rest = m.group("name"), (m.group("desc") or "").strip(), m.group("rest")
            if m.group("colon") or re.match(r"(?i)^speaker", name):
                is_speaker = True

        if is_speaker:
            if current is not None:
                flush(*current, [])
            current = (name, desc)
            if rest:
                flush(name, desc, [rest])
                current = None
        elif current is not None:
            speakers.append((current[0], current[1], line))
            current = None
        # else: narration / prose without a tag — skipped

    if current is not None:
        flush(*current, [])
    return speakers


def build_plan(
    speakers: list[tuple[str, str, str]],
    overrides: dict[str, str],
) -> list[tuple[str, str, str, str]]:
    """Assign a voice to each speaker. Returns (name, desc, voice, utterance)."""
    voices: dict[str, str] = {}
    taken: set[str] = set()
    for name, desc, _ in speakers:
        if name in voices:
            continue
        if name in overrides:
            voices[name] = overrides[name]
        else:
            voices[name] = choose_voice(desc, taken)
    return [(n, d, voices[n], u) for n, d, u in speakers]


# ------------------------------------------------------------- synthesis ---
def _strip_id3(data: bytes) -> bytes:
    """Remove ID3v2 tags so mp3 streams concatenate cleanly."""
    i = 0
    while i + 10 <= len(data) and data[i:i + 3] == b"ID3":
        size = (((data[i + 6] & 0x7F) << 21) | ((data[i + 7] & 0x7F) << 14)
                | ((data[i + 8] & 0x7F) << 7) | (data[i + 9] & 0x7F))
        i += 10 + size
    return data[i:]


async def _save_with_retry(communicate: edge_tts.Communicate, path: Path,
                           attempts: int = 3, delay: float = 1.5) -> None:
    """communicate.save with retries for transient service errors."""
    for attempt in range(1, attempts + 1):
        try:
            await communicate.save(str(path))
            return
        except edge_tts.exceptions.Error as e:
            if attempt == attempts:
                raise
            wait = delay * attempt
            print(f"  ! {type(e).__name__} on {path.name}, retry {attempt}/{attempts - 1} "
                  f"in {wait:.0f}s ...", file=sys.stderr)
            await asyncio.sleep(wait)


async def synthesize(plan: list[tuple[str, str, str, str]], output: Path,
                     rate: str = "-15%", volume: str = "+0%", pitch: str = "+0Hz") -> None:
    """Synthesize every utterance in order and concatenate into one mp3."""
    chunks: list[bytes] = []
    with tempfile.TemporaryDirectory() as tmp:
        for i, (_name, _desc, voice, utterance) in enumerate(plan):
            tmpfile = Path(tmp) / f"{i:03d}.mp3"
            communicate = edge_tts.Communicate(utterance, voice,
                                               rate=rate, volume=volume, pitch=pitch)
            await _save_with_retry(communicate, tmpfile)
            chunks.append(_strip_id3(tmpfile.read_bytes()))
    output.write_bytes(b"".join(chunks))

    size_kb = output.stat().st_size / 1024
    print(f"Saved: {output} ({size_kb:.1f} KB, {len(chunks)} lines)", file=sys.stderr)


# ------------------------------------------------------------------- main ---
def _fix_negative_values(argv: list[str]) -> list[str]:
    """Rewrite `--rate -15%` as `--rate=-15%` so argparse accepts values
    starting with '-' (which it would otherwise parse as option flags)."""
    value_opts = {"--rate", "--volume", "--pitch"}
    fixed: list[str] = []
    i = 0
    while i < len(argv):
        arg = argv[i]
        if (
            arg in value_opts
            and i + 1 < len(argv)
            and re.fullmatch(r"[+-]\d+(?:\.\d+)?[a-zA-Z%]*", argv[i + 1])
        ):
            fixed.append(f"{arg}={argv[i + 1]}")
            i += 2
            continue
        fixed.append(arg)
        i += 1
    return fixed


def main() -> None:
    sys.argv = [sys.argv[0], *_fix_negative_values(sys.argv[1:])]
    parser = argparse.ArgumentParser(
        description="Convert a Markdown dialog into a multi-speaker mp3.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            'Tag formats: "Speaker-1 (adult male): 你好"  or tag on its own line.\n'
            'Override voices: --map "Speaker-2=zh-CN-XiaoyiNeural"  (repeatable).\n'
            "See `python tts.py --list-voices` for all available voices."
        ),
    )
    parser.add_argument("dialog", help="Path to the dialog markdown file")
    parser.add_argument("-o", "--output", help="Output mp3 (default: <dialog name>.mp3)")
    parser.add_argument("--rate", default="-15%", help="Speaking rate, e.g. +10% or -15% (default: -15%)")
    parser.add_argument("--volume", default="+0%", help="Volume, e.g. +10% or -20%")
    parser.add_argument("--pitch", default="+0Hz", help="Pitch, e.g. +10Hz or -5Hz")
    parser.add_argument(
        "--map", action="append", default=[], metavar="NAME=VOICE",
        help='Assign a specific voice, e.g. --map "Speaker-1=zh-CN-YunjianNeural"',
    )
    parser.add_argument("--dry-run", action="store_true",
                        help="Only print the speaker→voice plan, do not synthesize")
    args = parser.parse_args()

    overrides: dict[str, str] = {}
    for item in args.map:
        if "=" not in item:
            parser.error(f"--map expects NAME=VOICE, got: {item!r}")
        name, voice = item.split("=", 1)
        overrides[name.strip()] = voice.strip()

    path = Path(args.dialog)
    if not path.is_file():
        print(f"File not found: {path}", file=sys.stderr)
        sys.exit(1)
    text = path.read_text(encoding="utf-8")

    speakers = parse_dialog(text)
    if not speakers:
        print("No tagged speakers found. Use tags like:  Speaker-1 (adult male): 你好", file=sys.stderr)
        sys.exit(1)

    plan = build_plan(speakers, overrides)

    print("Voice plan:", file=sys.stderr)
    for name, desc, voice, _ in {p[0]: p for p in plan}.values():
        print(f"  {name:<12} ({desc or '—':<16}) → {voice}", file=sys.stderr)
    print(f"  {len(plan)} line(s) from {len({p[0] for p in plan})} speaker(s)", file=sys.stderr)

    if args.dry_run:
        return

    output = Path(args.output) if args.output else path.with_suffix(".mp3")
    if output.exists():
        output.unlink()
    asyncio.run(synthesize(plan, output, args.rate, args.volume, args.pitch))


if __name__ == "__main__":
    main()
