from src.speech_to_text import record_audio, speech_to_text
from src.responder import respond, start_alarm_watcher
from src.text_to_speech import text_to_speech, play_audio

if __name__ == "__main__":
    start_alarm_watcher()
    print("\n===== AI VOICE ASSISTANT =====")

    while True:
        cmd = input("\nENTER = English, t = Tamil, q = quit: ").strip().lower()
        if cmd == "q":
            break

        wav_file = record_audio(duration=5)
        text, language = speech_to_text(wav_file, language="ta" if cmd == "t" else "en")

        print(f"\nLanguage          : {language}")
        print(f"You said          : {text}")

        if not text:
            print("\nNo speech detected. Please try again.")
            continue

        response, intent, score = respond(text)

        print(f"Intent            : {intent}")
        print(f"Decision Score    : {score:.4f}")
        print(f"Assistant         : {response}")

        try:
            mp3_file = text_to_speech(response)
            play_audio(mp3_file)
        except Exception as e:
            print(f"[TTS failed, text reply only]: {e}")