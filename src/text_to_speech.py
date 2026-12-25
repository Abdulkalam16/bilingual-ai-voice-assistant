import os
import time
import asyncio
import edge_tts

TAMIL_VOICE = "ta-IN-PallaviNeural"
ENGLISH_VOICE = "en-US-AriaNeural"

def detect_tamil(text):
    return any("\u0B80" <= ch <= "\u0BFF" for ch in text)

async def _generate_speech(text, output_file):
    voice = TAMIL_VOICE if detect_tamil(text) else ENGLISH_VOICE
    communicate = edge_tts.Communicate(text, voice)
    await communicate.save(output_file)

def text_to_speech(text, output_file=None):
    if output_file is None:
        os.makedirs("temp_audio", exist_ok=True)
        output_file = os.path.join("temp_audio", f"reply_{int(time.time() * 1000)}.mp3")
    asyncio.run(_generate_speech(text, output_file))
    return os.path.abspath(output_file)

def play_audio(file_path):
    os.startfile(os.path.abspath(file_path))


if __name__ == "__main__":
    test_text = " hi sir AI Voice Assistant."
    mp3_file = text_to_speech(test_text)
    print(f"Voice generated: {mp3_file}")
    play_audio(mp3_file)
