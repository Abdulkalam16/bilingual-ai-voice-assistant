import sounddevice as sd
from scipy.io.wavfile import write
from faster_whisper import WhisperModel

print("Loading Whisper model...")
whisper_model = WhisperModel("small", device="cpu", compute_type="int8")


def record_audio(filename="temp_input.wav", duration=5, fs=16000):
    print(f"\ntalk ({duration} seconds)...")

    audio = sd.rec(
        int(duration * fs),
        samplerate=fs,
        channels=1,
        dtype="int16"
    )
    sd.wait()

    print("Maximum audio level:", abs(audio).max())

    write(filename, fs, audio)
    print("Record finish.")
    return filename


def speech_to_text(audio_path, language=None):
    segments, info = whisper_model.transcribe(
        audio_path,
        beam_size=5,
        language=language,      # None = auto-detect, "ta" = Tamil, "en" = English
        vad_filter=True,        # silence remove 
    )
    text = " ".join(seg.text for seg in segments).strip()
    return text, info.language

if __name__ == "__main__":
    wav_file = record_audio(duration=5)
    text, lang = speech_to_text(wav_file)
    print(f"\nDetected Language : {lang}")
    print(f"Recognized Text   : {text}")