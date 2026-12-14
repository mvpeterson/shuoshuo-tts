# chinese-text2speech

Chinese text-to-speech using [edge-tts](https://pypi.org/project/edge-tts/) neural voices over the network.

## Setup

```bash
python3 -m venv .venv          # or: uv venv .venv
.venv/bin/pip install -r requirements.txt
```

Or let `uv` manage the environment (the project has a `pyproject.toml`):

```bash
cd chinese-text2speech
uv run python tts.py "你好，世界！"     # deps install automatically on first run
```

## Usage

```bash
# Speak a string (default voice: zh-CN-YunyangNeural, output: output.mp3)
.venv/bin/python tts.py "你好，世界！"

# Pick a voice, output file, speed
.venv/bin/python tts.py --voice zh-CN-YunjianNeural "欢迎收听" -o welcome.mp3 --rate +15%

# Read text from a UTF-8 file or stdin
.venv/bin/python tts.py --textfile article.txt -o article.mp3
echo "你好" | .venv/bin/python tts.py - -o hello.mp3

# List all available Chinese voices
.venv/bin/python tts.py --list-voices
```

## Popular voices

| Short name  | Voice name               | Gender | Style          |
|-------------|--------------------------|--------|----------------|
| `xiaoxiao`  | zh-CN-XiaoxiaoNeural     | 女     | 温暖自然         |
| `xiaoyi`    | zh-CN-XiaoyiNeural       | 女     | 活泼           |
| `xiaoxuan`  | zh-CN-XiaoxuanNeural     | 女     | 新闻播报       |
| `yunjian`   | zh-CN-YunjianNeural      | 男     | 沉稳           |
| `yunxi`     | zh-CN-YunxiNeural        | 男     | 阳光           |
| `yunxia`    | zh-CN-YunxiaNeural       | 男     | 新闻           |
| `yunyang`   | zh-CN-YunyangNeural      | 男     | 纪录片（默认）  |

`--list-voices` shows all 14, including Cantonese (`zh-HK`) and Taiwanese (`zh-TW`).

## Multi-speaker dialogs (`dialog_tts.py`)

Turn a markdown dialog into one mp3 where every speaker has a distinct voice.

### Dialog file format

Tag each line with `Speaker-N (description): text` (bold/heading styles and a tag on its
own line also work):
[dialog_agent.py](dialog_agent.py)
```markdown
Speaker-1 (adult male): 你好，欢迎光临！
Speaker-2 (young female): 你好，我们两个人。
```

The parenthetical description drives voice selection (gender + age keywords):

| Hint words | Pools tried |
|------------|-------------|
| female | Xiaoxiao → Xiaoyi → Xiaoxuan |
| male | Yunyang → Yunjian → Yunxia → Yunxi |
| + young | same defaults first, then age-fit variants |
| + elder | Xiaoxuan (F) / Yunyang (M) first |

Defaults: first female speaker → **Xiaoxiao**, first male speaker → **Yunyang**.
Speakers never share a voice — extra same-gender speakers cycle through the pool.

### Usage

```bash
# Synthesize (default output: <dialog name>.mp3)
uv run python dialog_tts.py dialog_hsk1.md

# Output file, slower speech, volume/pitch
uv run python dialog_tts.py dialog_hsk1.md -o out.mp3 --rate -15% --volume +10%

# Show the speaker→voice plan without synthesizing
uv run python dialog_tts.py dialog_hsk1.md --dry-run

# Force a specific voice for one speaker (repeatable)
uv run python dialog_tts.py dialog_hsk1.md --map "Speaker-2=zh-CN-XiaoyiNeural"
```

Notes:

- All `--rate` / `--volume` / `--pitch` values apply to every speaker; speakers differ
  by voice, not speed.
- Lines without a speaker tag (narration, headings, code blocks) are skipped.
- Each utterance is synthesized separately and concatenated (ID3 tags stripped), so the
  result is one continuous mp3 in dialog order.
- Transient service errors are retried 3× with backoff.
- Example dialogs: `dialog_example.md` (restaurant), `dialog_hsk1.md` (friends, HSK 1–2), `dialog_hsk1_phone.md` (phone call, HSK 1–2)

## LLM-generated dialogs (`dialog_agent.py`)

Generate a dialog with a local LLM (Ollama) based on the learner's vocabulary list
(`my-chinese-vocab.md` by default), then synthesize it — one command for text + audio.

Pipeline: vocab file → LLM prompt (enforces the speaker-tag format and HSK 1–2 level)
→ Ollama `/api/chat` (plain HTTP, no extra dependencies) → validated `.md`
→ `dialog_tts.py` synthesis.

`qwen3.8:27b` context limit is about `131072` when deployed with Ollama on RTX3090 (24GB). 

Rough estimate: `131,072 tokens ≈ 65,000–130,000` Chinese characters, 
i.e. roughly `40,000–80,000 词 (words)` — the exact ratio depends on the tokenizer 
(Chinese-efficient tokenizers like Qwen's get closer to 1 token per character, Western-centric ones closer to 2).


```bash
# Basic run (model/server from env vars or --model/--server)
OLLAMA_SERVER_URL="http://127.0.0.1:11434" OLLAMA_MODEL="qwen3.8:27b" \
  uv run python dialog_agent.py

# Situation hint, custom outputs
OLLAMA_SERVER_URL="http://127.0.0.1:11434" OLLAMA_MODEL="qwen3.8:27b" \
  uv run python dialog_agent.py --topic "at a noodle shop" -o dialog_noodles.md

# Options
uv run python dialog_agent.py --help
#   --vocab FILE        vocabulary markdown (default my-chinese-vocab.md)
#   --topic TEXT        situation hint for the dialog
#   --model / --server  default qwen3.8:27b / http://localhost:11434 (env: OLLAMA_MODEL, OLLAMA_SERVER_URL)
#   --temperature 0.8   sampling temperature
#   -o, --out FILE      dialog .md (default dialog_generated_<timestamp>.md)
#   -a, --audio FILE    mp3 output (default: <dialog name>.mp3)
#   --no-audio          skip synthesis
#   --map NAME=VOICE    same voice overrides as dialog_tts.py
```

The model output is filtered to well-formed `Speaker-N (...): text` lines before saving,
so stray commentary or code fences don't break the TTS step.

## Notes

- Default speaking rate is **-15%** (slightly slower, for learners) in both `tts.py` and
  `dialog_tts.py` / `dialog_agent.py`; override with `--rate +0%` etc.
- Output is MP3 (24 kHz, 48 kbps). Convert with `ffmpeg` if you need WAV/other formats.
- Requires internet access (voices are synthesized by Microsoft's free service).
- `zh-CN-XiaomengNeural`, `zh-CN-XiaoshuangNeural`, `zh-CN-XiaochenNeural` currently
  fail with "connection closed before audio" — avoid them and use the voices above.
