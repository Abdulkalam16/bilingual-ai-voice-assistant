import ctypes
import os
import time

import src.responder as responder
from src.speech_to_text import record_audio, speech_to_text
from src.text_to_speech import text_to_speech

# Extra ways Whisper may write a spoken yes / no
responder.YES_WORDS.update({"yeah", "yep"})
responder.NO_WORDS.update({"nope", "இல்ல", "வேணாம்"})

_notes = None  # (answer function, model, chunks, vectors), loaded on first use


def play_and_wait(path):
    """Play an MP3 and return only when it has finished (Windows)."""
    mci = ctypes.windll.winmm.mciSendStringW
    mci("close reply", None, 0, None)
    try:
        if mci(f'open "{os.path.abspath(path)}" type mpegvideo alias reply', None, 0, None) != 0:
            raise RuntimeError("could not open audio")
        if mci("play reply wait", None, 0, None) != 0:
            raise RuntimeError("could not play audio")
    finally:
        mci("close reply", None, 0, None)


def speak(text):
    try:
        play_and_wait(text_to_speech(text))
        time.sleep(0.25)
    except Exception as e:
        print(f"[TTS failed, text reply only]: {e}")


def speak_offline(text):
    """Windows built-in voice (SAPI), works without internet."""
    try:
        import comtypes.client
        comtypes.client.CreateObject("SAPI.SpVoice").Speak(text)
    except Exception as e:
        print(f"[Offline voice failed, text reply only]: {e}")


def listen(seconds, lang):
    try:
        wav_file = record_audio(duration=seconds)
        text, _ = speech_to_text(wav_file, language=lang)
    except Exception as e:
        print(f"[Audio/STT error]: {e}")
        return ""
    text = (text or "").strip()
    if not any(ch.isalnum() for ch in text):
        return ""
    print(f"You said          : {text}")
    return text


def answer(text):
    try:
        reply, intent, score = responder.respond(text)
    except Exception as e:
        print(f"[Responder error]: {e}")
        return
    print(f"Intent            : {intent}")
    print(f"Decision Score    : {score:.4f}")
    print(f"Assistant         : {reply}")
    speak(reply)


def answer_from_notes(question):
    """Offline PDF Q&A. Never calls Gemini or Edge TTS."""
    global _notes
    try:
        if _notes is None:
            print("Loading notes...")
            from src.rag.pipeline import answer as rag_answer
            from src.rag.retriever import build_index, load_model
            model = load_model()
            chunks, vectors = build_index(model)
            if not chunks:
                print("Put at least one PDF inside the 'documents' folder.")
                return
            _notes = (rag_answer, model, chunks, vectors)
        rag_answer, model, chunks, vectors = _notes
        start = time.time()
        reply, sources = rag_answer(question, model, chunks, vectors)
    except Exception as e:
        print(f"[Notes error. Is Ollama running?]: {e}")
        return
    print(f"Assistant         : {reply}")
    for file, page in sources:
        print(f"  Source: {file}, page {page}")
    print(f"  Time: {time.time() - start:.1f} s")
    speak_offline(reply)


if __name__ == "__main__":
    responder.start_alarm_watcher()
    print("\n===== AI VOICE ASSISTANT =====")

    try:
        while True:
            cmd = input(
                "\nENTER = English, t = Tamil, n = Notes, q = quit (or type): "
            ).strip()
            lower = cmd.lower()
            if lower == "q":
                break

            # Notes mode: "n" to speak, or "n your question" to type
            if lower == "n" or lower.startswith("n "):
                question = cmd[2:].strip() or listen(6, "en")
                if question:
                    answer_from_notes(question)
                else:
                    print("\nNo speech detected. Please try again.")
                continue

            used_voice = lower in ("", "t")
            if used_voice:
                lang = "ta" if lower == "t" else "en"
                text = listen(5, lang)
                if not text:
                    print("\nNo speech detected. Please try again.")
                    continue
            elif len(cmd) == 1:
                print("Use ENTER, t, n, q, or type a full command.")
                continue
            else:
                text = cmd
                lang = "ta" if any("\u0B80" <= ch <= "\u0BFF" for ch in text) else "en"

            answer(text)

            while responder._pending is not None:
                reply_text = (listen(4, lang) if used_voice
                              else input("Confirm (yes/no): ").strip())
                if not reply_text:
                    responder._pending, responder._retried = None, False
                    msg = ("சரி, எதுவும் செய்யப்படவில்லை." if lang == "ta"
                           else "No answer, so nothing was changed.")
                    print(f"Assistant         : {msg}")
                    speak(msg)
                    break
                answer(reply_text)
    except KeyboardInterrupt:
        print("\nExiting...")