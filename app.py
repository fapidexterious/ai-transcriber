import os
from datetime import datetime
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from groq import Groq

GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise RuntimeError("Set GROQ_API_KEY in environment")

client = Groq(api_key=GROQ_API_KEY)
app = FastAPI()


def seconds_to_mmss(seconds: float) -> str:
    m = int(seconds // 60)
    s = int(seconds % 60)
    return f"{m:02d}:{s:02d}"


@app.post("/transcribe")
async def transcribe(audio: UploadFile = File(...)):
    if not audio.filename:
        raise HTTPException(status_code=400, detail="No filename")
    data = await audio.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty file")

    # 1) Transcription with timestamps
    transcription = client.audio.transcriptions.create(
        file=(audio.filename, data),
        model="whisper-large-v3-turbo",
        response_format="verbose_json",
        timestamp_granularities=["segment"],
        language="en",
        temperature=0.0,
    )

    full_text = transcription.text

    # Build timestamped transcript in Markdown
    segments_md = []
    for seg in transcription.segments:
        start = seconds_to_mmss(seg.start)
        end = seconds_to_mmss(seg.end)
        segments_md.append(f"- **[{start}–{end}]** {seg.text.strip()}")
    segments_block = "\n".join(segments_md)

    # 2) Summary + key points
    summary_prompt = f"""
You summarize spoken notes into Markdown.

Transcript:
\"\"\"{full_text}\"\"\"

Return Markdown with:

## Summary
(3–6 sentences)

## Key Points
- bullet list

If any:
## Actions
- action items
"""

    summary_resp = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": "You write clean Markdown summaries."},
            {"role": "user", "content": summary_prompt},
        ],
        temperature=0.3,
    )

    summary_md = summary_resp.choices[0].message.content

    now = datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")

    md = f"""# Transcribed Note – {now}

**Source:** `{audio.filename}`  
**Models:** whisper-large-v3-turbo + llama-3.3-70b-versatile

---

{summary_md}

---

## Timestamped Transcript

{segments_block}
"""

    return JSONResponse(
        {
            "status": "ok",
            "markdown": md,
            "filename_suggestion": f"{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.md",
        }
    )
