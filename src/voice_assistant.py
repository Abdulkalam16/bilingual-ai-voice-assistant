from src.speech_to_text import record_audio, speech_to_text
from src.responder import respond, start_alarm_watcher
from src.text_to_speech import text_to_speech, play_audio

if __name__ == "__main__":
    start_alarm_watcher()
    print("\n===== AI VOICE ASSISTANT =====")

    while True:
        cmd = input("\nPress ENTER to speak (or type 'q' to quit): ").strip().lower()
        if cmd == "q":
            break

        wav_file = record_audio(duration=5)
        text, language = speech_to_text(wav_file)

        print(f"\nDetected Language : {language}")
        print(f"You said          : {text}")

        if text:
            response, intent, score = respond(text)

            print(f"Intent            : {intent}")
            print(f"Decision Score    : {score:.4f}")
            print(f"Assistant         : {response}")

            mp3_file = text_to_speech(response)
            play_audio(mp3_file)
        else:
            print("\nNo speech detected. Please try again.")
