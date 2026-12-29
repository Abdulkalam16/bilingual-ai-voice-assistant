import ctypes
import os
import time

import src.responder as responder
from src.speech_to_text import record_audio, speech_to_text
from src.text_to_speech import text_to_speech

# Extra ways Whisper may write a spoken yes / no
responder.YES_WORDS.update({"yeah", "yep"})
responder.NO_WORDS.update({"nope", "இல்ல", "வேணாம்"})


def play_and_wait(path):
    """Play an MP3 and return only when it has finished (Windows)."""
    full_path = os.path.abspath(path)
    mci = ctypes.windll.winmm.mciSendStringW
    mci("close reply", None, 0, None)  # clear any stale alias
    try:
        rc = mci(f'open "{full_path}" type mpegvideo alias reply', None, 0, None)
        if rc != 0:
            raise RuntimeError(f"MCI open failed (code {rc})")
        rc = mci("play reply wait", None, 0, None)
        if rc != 0:
            raise RuntimeError(f"MCI play failed (code {rc})")
    finally:
        mci("close reply", None, 0, None)


def speak(text):
    try:
        play_and_wait(text_to_speech(text))
        time.sleep(0.25)  # avoid mic picking up speaker echo
    except Exception as e:
        print(f"[TTS failed, text reply only]: {e}")


def listen(seconds, lang):
    try:
        wav_file = record_audio(duration=seconds)
        text, _ = speech_to_text(wav_file, language=lang)
    except Exception as e:
        print(f"[Audio/STT error]: {e}")
        return ""
    text = (text or "").strip()
    if not any(ch.isalnum() for ch in text):  # ignore "...", whitespace, noise
        return ""
    print(f"You said          : {text}")
    text, language = speech_to_text(wav_file, language=lang)

    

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


if __name__ == "__main__":
    responder.start_alarm_watcher()
    print("\n===== AI VOICE ASSISTANT =====")

    try:
        while True:
            cmd = input(
                "\nENTER = English, t = Tamil, q = quit (or type a command): "
            ).strip()
            lower = cmd.lower()
            if lower == "q":
                break

            used_voice = lower in ("", "t")
            if used_voice:
                lang = "ta" if lower == "t" else "en"
                text = listen(5, lang)
                if not text:
                    print("\nNo speech detected. Please try again.")
                    continue
            elif len(cmd) == 1:
                print("Use ENTER (English), t (Tamil), q (quit), or type a full command.")
                continue
            else:
                # Typed fallback for quiet testing or noisy demo halls
                text = cmd
                lang = "ta" if any("\u0B80" <= ch <= "\u0BFF" for ch in text) else "en"

            answer(text)

            # A confirmation question is waiting: listen/prompt again immediately
            while responder._pending is not None:
                reply_text = (
                    listen(4, lang)
                    if used_voice
                    else input("Confirm (yes/no): ").strip()
                )
                if not reply_text:
                    responder._pending, responder._retried = None, False
                    msg = (
                        "சரி, எதுவும் செய்யப்படவில்லை."
                        if lang == "ta"
                        else "No answer, so nothing was changed."
                    )
                    print(f"Assistant         : {msg}")
                    speak(msg)
                    break
                answer(reply_text)
    except KeyboardInterrupt:
        print("\nExiting...")
