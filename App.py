import os
import time
import streamlit as st
from src.speech_to_text import speech_to_text
from src.responder import respond
from src.text_to_speech import text_to_speech

st.set_page_config(
    page_title="Tamil/English AI Voice Assistant",
    page_icon="🎙️",
    layout="centered"
)

st.title("🎙️ Tamil / English AI Voice Assistant")
st.caption("Whisper STT + Linear SVM Intent Classifier + Edge-TTS")

if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("meta"):
            st.caption(msg["meta"])
        if msg.get("audio"):
            st.audio(msg["audio"], format="audio/mp3")

# Sidebar for Mic Input & Controls
with st.sidebar:
    st.header("🎤 Voice Input")
    audio_bytes = st.audio_input("Mic-a click panni Tamil/English-la pesunga")
    if st.button("🗑️ Clear Chat"):
        st.session_state.messages = []
        st.rerun()

# Text input box
text_query = st.chat_input("Alladhu inga type pannunga...")

user_text = None
detected_lang = None

# 1. Handle Voice Input
if audio_bytes is not None:
    audio_id = hash(audio_bytes.getvalue())
    if st.session_state.get("last_audio_id") != audio_id:
        st.session_state["last_audio_id"] = audio_id
        os.makedirs("temp_audio", exist_ok=True)
        temp_wav = os.path.join("temp_audio", f"web_in_{int(time.time() * 1000)}.wav")
        with open(temp_wav, "wb") as f:
            f.write(audio_bytes.getvalue())

        with st.spinner("Listening & converting speech..."):
            user_text, detected_lang = speech_to_text(temp_wav)

# 2. Handle Text Input
elif text_query:
    user_text = text_query.strip()

# Process Input -> Intent -> Reply -> TTS
if user_text:
    st.session_state.messages.append({"role": "user", "content": user_text})
    with st.chat_message("user"):
        st.markdown(user_text)

    response, intent, score = respond(user_text, language=detected_lang)
    meta_info = f"Intent: `{intent}` | Score: `{score:.2f}`" + (
        f" | Lang: `{detected_lang}`" if detected_lang else ""
    )

    with st.spinner("Generating voice reply..."):
        mp3_path = text_to_speech(response)
        with open(mp3_path, "rb") as f:
            mp3_data = f.read()

    st.session_state.messages.append({
        "role": "assistant",
        "content": response,
        "meta": meta_info,
        "audio": mp3_data
    })

    with st.chat_message("assistant"):
        st.markdown(response)
        st.caption(meta_info)
        st.audio(mp3_data, format="audio/mp3", autoplay=True)
