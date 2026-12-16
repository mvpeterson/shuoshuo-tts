#!/usr/bin/env python3
"""Chinese text-to-speech using the edge-tts library.

Examples:
    # Speak a string (default voice: zh-CN-YunyangNeural)
    python tts.py "你好，世界！这是一段测试。"

    # Use a specific voice and output file
    python tts.py --voice zh-CN-YunjianNeural "欢迎收听" -o welcome.mp3

    # Read text from a file
    python tts.py --textfile article.txt -o article.mp3

    # Read text from stdin
    echo "你好" | python tts.py - -o hello.mp3

    # Adjust speed / volume / pitch (percent-style: +10%, -10%)
    python tts.py "快一点" --rate +20% --volume +10%

    # List all available Chinese voices
    python tts.py --list-voices
"""

import argparse
import asyncio
import re
import sys
from pathlib import Path

import edge_tts

DEFAULT_VOICE = "zh-CN-YunyangNeural"

# Common Chinese voices for quick reference (full list via --list-voices)
POPULAR_VOICES = {
    "yunyang": "zh-CN-YunyangNeural",        # 男声，新闻/纪录片（默认）
    "xiaoxiao": "zh-CN-XiaoxiaoNeural",      # 女声，温暖自然
    "xiaoyi": "zh-CN-XiaoyiNeural",          # 女声，活泼
    "xiaoxuan": "zh-CN-XiaoxuanNeural",      # 女声，新闻播报
    "yunjian": "zh-CN-YunjianNeural",        # 男声，沉稳
    "yunxi": "zh-CN-YunxiNeural",            # 男声，阳光
    "yunxia": "zh-CN-YunxiaNeural",          # 男声，新闻
    "xiaomo": "zh-CN-XiaomoNeural",          # 女声，情感
    "xiaohan": "zh-CN-XiaohanNeural",        # 女声，俏皮
    "lulu": "zh-CN-LiuQingNeural",           # 女声
}


async def list_chinese_voices() -> None:
    """Print all available Chinese voices from the Edge service."""
    voices = await edge_tts.list_voices()
    zh = [v for v in voices if v["Locale"].startswith("zh")]
    zh.sort(key=lambda v: (v["Locale"], v["ShortName"]))
    print(f"{'ShortName':<35} {'Gender':<8} Locale")
    print("-" * 60)
    for v in zh:
        print(f"{v['ShortName']:<35} {v['Gender']:<8} {v['Locale']}")
    print(f"\n{len(zh)} Chinese voices available.")


MAX_TTS_TRIES = 3  # edge-tts intermittently drops the connection (close code
                   # 1006 / IncompleteAudio) — retry before giving up


async def synth(
    text: str,
    voice: str,
    output: Path,
    rate: str,
    volume: str,
    pitch: str,
) -> None:
    """Convert text to speech and save to an mp3 file (with retries)."""
    last_exc: Exception | None = None
    for attempt in range(1, MAX_TTS_TRIES + 1):
        try:
            communicate = edge_tts.Communicate(text, voice, rate=rate, volume=volume, pitch=pitch)
            print(f"Synthesizing with voice: {voice} ...", file=sys.stderr)
            await communicate.save(str(output))
            last_exc = None
            break
        except Exception as exc:
            last_exc = exc
            print(f"  synthesis attempt {attempt}/{MAX_TTS_TRIES} failed: {exc}", file=sys.stderr)
            if attempt < MAX_TTS_TRIES:
                await asyncio.sleep(2.0 * attempt)
    if last_exc is not None:
        raise last_exc
    size_kb = output.stat().st_size / 1024
    print(f"Saved: {output} ({size_kb:.1f} KB)", file=sys.stderr)


def read_text(args_text: list[str], textfile: str | None) -> str:
    """Resolve the input text from arguments, a file, or stdin."""
    if textfile:
        text = Path(textfile).read_text(encoding="utf-8").strip()
    elif args_text == ["-"]:
        text = sys.stdin.read().strip()
    elif args_text:
        text = " ".join(args_text).strip()
    else:
        print("No text provided. Pass text, --textfile, or use '-' for stdin.", file=sys.stderr)
        sys.exit(1)

    if not text:
        print("Input text is empty.", file=sys.stderr)
        sys.exit(1)
    return text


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
        description="Chinese text-to-speech.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Popular voices (use --voice):\n"
            + "\n".join(f"  {k:<10} {v}" for k, v in POPULAR_VOICES.items())
            + "\n\nTip: full list of voices with --list-voices"
        ),
    )
    parser.add_argument("text", nargs="*", help="Text to speak, or '-' to read from stdin")
    parser.add_argument("--textfile", "-f", help="Read text from a UTF-8 file instead")
    parser.add_argument(
        "--voice", "-v",
        default=DEFAULT_VOICE,
        help=f"Voice name (default: {DEFAULT_VOICE}) or a short name like 'yunjian'",
    )
    parser.add_argument("-o", "--output", help="Output mp3 file (default: output.mp3)")
    parser.add_argument("--rate", default="-15%", help="Speaking rate, e.g. +10%% or -20%% (default: -15%%)")
    parser.add_argument("--volume", default="+0%", help="Volume, e.g. +10%% or -20%%")
    parser.add_argument("--pitch", default="+0Hz", help="Pitch, e.g. +10Hz or -5Hz")
    parser.add_argument("--list-voices", action="store_true", help="List all Chinese voices and exit")
    args = parser.parse_args()

    if args.list_voices:
        asyncio.run(list_chinese_voices())
        return

    voice = POPULAR_VOICES.get(args.voice.lower(), args.voice)
    text = read_text(args.text, args.textfile)
    output = Path(args.output) if args.output else Path("output.mp3")

    asyncio.run(synth(text, voice, output, args.rate, args.volume, args.pitch))


if __name__ == "__main__":
    main()
