from concurrent.futures import ThreadPoolExecutor
from dotenv import load_dotenv
import os
import requests
from pydub import AudioSegment

load_dotenv()

SARVAM_PIECE_SECONDS = 25
SARVAM_STT_TRANSLATE_URL = "https://api.sarvam.ai/speech-to-text-translate"
SARVAM_MODEL = os.getenv("SARVAM_STT_MODEL", "saaras:v2.5")


def _send_to_sarvam(piece_path: str) -> str:
    api_key = os.getenv("SARVAM_API_KEY")
    if not api_key:
        raise RuntimeError("SARVAM_API_KEY is not set in environment / .env")

    headers = {"api-subscription-key": api_key}
    with open(piece_path, "rb") as f:
        files = {"file": (os.path.basename(piece_path), f, "audio/wav")}
        data = {"model": SARVAM_MODEL, "with_diarization": "false"}
        response = requests.post(
            SARVAM_STT_TRANSLATE_URL,
            headers=headers,
            files=files,
            data=data,
            timeout=120,
        )

    if not response.ok:
        print(f"\n❌ Sarvam returned {response.status_code}")
        print(f"Response body: {response.text}\n")
        response.raise_for_status()

    return response.json().get("transcript", "")


def transcribe_chunk_sarvam(chunk_path: str) -> str:
    if not os.getenv("SARVAM_API_KEY"):
        raise RuntimeError("SARVAM_API_KEY is not set in environment / .env")

    audio = AudioSegment.from_wav(chunk_path)
    piece_ms = SARVAM_PIECE_SECONDS * 1000
    piece_paths = []

    for i, start in enumerate(range(0, len(audio), piece_ms)):
        piece = audio[start : start + piece_ms]
        piece_path = f"{chunk_path}_sv_{i}.wav"
        piece.export(piece_path, format="wav")
        piece_paths.append(piece_path)

    print(f"  → Sending {len(piece_paths)} piece(s) to Sarvam in parallel...")

    try:
        with ThreadPoolExecutor(max_workers=4) as executor:
            results = list(executor.map(_send_to_sarvam, piece_paths))
    finally:
        for p in piece_paths:
            if os.path.exists(p):
                os.remove(p)

    return " ".join(results).strip()


def transcribe_chunk(chunk_path: str) -> str:
    return transcribe_chunk_sarvam(chunk_path)


def transcribe_all(chunks: list) -> str:
    full_transcript = ""
    print("Using Sarvam AI (parallel) for transcription.")

    for i, chunk in enumerate(chunks):
        print(f"Transcribing chunk {i + 1}/{len(chunks)}...")
        text = transcribe_chunk(chunk)
        full_transcript += text + " "

    print("Transcription complete.")
    return full_transcript.strip()