import ast
import json
import operator
import os
import re
import threading
import time
import subprocess
import webbrowser
from urllib.parse import quote_plus
from datetime import datetime, timezone, timedelta

from dotenv import load_dotenv
from google import genai
from google.genai import types

from src.intent import predict_intent
from src.rag.pipeline import answer as rag_answer, build_index, load_model


load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
gemini_client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None

CHAT_HISTORY = []
MAX_HISTORY_MESSAGES = 10
ALARM_FILE = os.path.join("data", "alarms.json")
_alarm_lock = threading.Lock()

ACTION_INTENTS = {"audio_volume_up", "audio_volume_down", "audio_volume_mute",
                  "audio_volume_other", "alarm_set", "alarm_remove", "open_app"}
ACTION_MIN_SCORE = 0.3
RULE_SCORE = 5.0

GREETINGS = {"hi", "hello", "hey", "hii", "vanakkam", "வணக்கம்", "ஹாய்", "ஹலோ", "ஹே"}

STATIC_REPLIES = {
    "ta": {
        "general_greet": "வணக்கம்! நான் உங்களுக்கு எப்படி உதவ முடியும்?",
        "play_music": "மன்னிக்கவும், இசை இயக்கும் வசதி இன்னும் இல்லை.",
        "weather_query": "மன்னிக்கவும், நேரடி வானிலை தகவல் இன்னும் இல்லை.",
        "news_query": "மன்னிக்கவும், நேரடி செய்திகள் இன்னும் இல்லை.",
    },
    "en": {
        "general_greet": "Hello! How can I help you today?",
        "play_music": "Sorry, I can't play music yet.",
        "weather_query": "Sorry, I can't check live weather yet.",
        "news_query": "Sorry, I can't fetch live news yet.",
    },
}


def _msg(lang, ta, en):
    return ta if lang == "ta" else en


def _has_word(t, words):
    """English words: whole-word match. Tamil words: substring match."""
    for w in words:
        if re.search(r"[\u0B80-\u0BFF]", w):
            if w in t:
                return True
        elif re.search(rf"\b{re.escape(w)}\b", t):
            return True
    return False


# ==========================================
# 1. DATE, TIME & SAFE MATH
# ==========================================
_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
}


def _eval_ast(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval_ast(node.left), _eval_ast(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval_ast(node.operand))
    raise ValueError("Unsupported math expression")


_EN_MATH_WORDS = [
    (r"\bmultiplied by\b", "*"), (r"\bdivided by\b", "/"), (r"\bdivide by\b", "/"),
    (r"\bplus\b", "+"), (r"\badd\b", "+"), (r"\bminus\b", "-"), (r"\btimes\b", "*"),
    (r"\binto\b", "*"), (r"(?<=\d)\s*x\s*(?=\d)", "*"),
]
_TA_MATH_WORDS = {"கூட்டல்": "+", "கழித்தல்": "-", "பெருக்கல்": "*", "வகுத்தல்": "/"}


def handle_math(text, lang):
    expr = text.lower()
    for pattern, sym in _EN_MATH_WORDS:
        expr = re.sub(pattern, f" {sym} ", expr)
    for word, sym in _TA_MATH_WORDS.items():
        expr = expr.replace(word, f" {sym} ")

    cleaned = "".join(ch for ch in expr if ch in "0123456789+-*/(). %").strip()

    if not any(op in cleaned for op in "+-*/%"):
        return None
    try:
        result = _eval_ast(ast.parse(cleaned, mode="eval").body)
        if isinstance(result, float):
            result = int(result) if result.is_integer() else round(result, 4)
        return _msg(lang, f"பதில் {result}.", f"The answer is {result}.")
    except Exception:
        return None


def handle_datetime(intent, lang):
    if intent == "datetime_convert":
        ist = datetime.now(timezone(timedelta(hours=5, minutes=30)))
        utc = ist.astimezone(timezone.utc)
        est = ist.astimezone(timezone(timedelta(hours=-5)))
        return _msg(
            lang,
            f"இந்திய நேரம் {ist:%I:%M %p}, UTC நேரம் {utc:%I:%M %p}, அமெரிக்க EST நேரம் {est:%I:%M %p}.",
            f"IST is {ist:%I:%M %p}, UTC is {utc:%I:%M %p}, and US EST is {est:%I:%M %p}.",
        )
    now = datetime.now()
    return _msg(
        lang,
        now.strftime("இப்போது நேரம் %I:%M %p, தேதி %d-%m-%Y."),
        now.strftime("The current time is %I:%M %p, date %d-%m-%Y."),
    )


# ==========================================
# 2. WINDOWS VOLUME CONTROL
# ==========================================
def _get_windows_volume():
    from pycaw.pycaw import AudioUtilities
    dev = AudioUtilities.GetSpeakers()
    if hasattr(dev, "EndpointVolume"):
        return dev.EndpointVolume
    from ctypes import cast, POINTER
    from comtypes import CLSCTX_ALL
    from pycaw.pycaw import IAudioEndpointVolume
    interface = dev.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
    return cast(interface, POINTER(IAudioEndpointVolume))


def handle_volume(intent, text, lang):
    t = text.lower()
    num_match = re.search(r"\b(\d{1,3})\b", text)
    n = int(num_match.group(1)) if num_match else None
    if n is None and _has_word(t, ("maximum", "max", "full")):
        n = 100

    wants_absolute = intent == "audio_volume_other" or _has_word(t, ("set", "to", "maximum", "max", "full"))
    target_pct = n if (n is not None and wants_absolute) else None
    step = n if (n is not None and not wants_absolute) else 15

    try:
        vol = _get_windows_volume()
        current = round(vol.GetMasterVolumeLevelScalar() * 100)

        if intent == "audio_volume_mute":
            is_muted = vol.GetMute()
            vol.SetMute(0 if is_muted else 1, None)
            return (_msg(lang, "ஒலி மீண்டும் இயக்கப்பட்டது.", "Audio unmuted.") if is_muted
                    else _msg(lang, "ஒலி நிறுத்தப்பட்டது.", "Audio muted."))

        if target_pct is not None and 0 <= target_pct <= 100:
            vol.SetMute(0, None)
            vol.SetMasterVolumeLevelScalar(target_pct / 100.0, None)
            return _msg(lang, f"ஒலி அளவு {target_pct} சதவீதமாக அமைக்கப்பட்டது.",
                        f"Volume set to {target_pct} percent.")

        if intent == "audio_volume_up":
            new_vol = min(100, current + step)
            vol.SetMute(0, None)
            vol.SetMasterVolumeLevelScalar(new_vol / 100.0, None)
            return _msg(lang, f"ஒலி {new_vol} சதவீதமாக அதிகரிக்கப்பட்டது.",
                        f"Volume increased to {new_vol} percent.")

        if intent == "audio_volume_down":
            new_vol = max(0, current - step)
            vol.SetMasterVolumeLevelScalar(new_vol / 100.0, None)
            return _msg(lang, f"ஒலி {new_vol} சதவீதமாக குறைக்கப்பட்டது.",
                        f"Volume decreased to {new_vol} percent.")

        return _msg(lang, f"தற்போதைய ஒலி அளவு {current} சதவீதம்.",
                    f"Current volume is at {current} percent.")

    except Exception as e:
        print(f"[Volume: pycaw failed -> {e}]")
        try:
            import pyautogui
            if intent == "audio_volume_mute":
                pyautogui.press("volumemute")
                return _msg(lang, "ஒலி மாற்றப்பட்டது.", "Toggled mute.")
            if intent == "audio_volume_up":
                pyautogui.press("volumeup", presses=5)
                return _msg(lang, "ஒலி அதிகரிக்கப்பட்டது.", "Volume increased.")
            if intent == "audio_volume_down":
                pyautogui.press("volumedown", presses=5)
                return _msg(lang, "ஒலி குறைக்கப்பட்டது.", "Volume decreased.")
        except Exception as e2:
            print(f"[Volume: pyautogui failed -> {e2}]")
        return _msg(lang, "மன்னிக்கவும், ஒலியை மாற்ற முடியவில்லை.",
                    "Sorry, I couldn't change the volume.")


# ==========================================
# 3. ALARMS (JSON file + background ringer)
# ==========================================
def _load_alarms():
    os.makedirs("data", exist_ok=True)
    if not os.path.exists(ALARM_FILE):
        return []
    try:
        with open(ALARM_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return []


def _save_alarms(alarms):
    os.makedirs("data", exist_ok=True)
    with open(ALARM_FILE, "w", encoding="utf-8") as f:
        json.dump(alarms, f, indent=2, ensure_ascii=False)


def _extract_alarm_time(text):
    """'in 5 minutes', '6:30 am', '7 pm', '18:15' -> 'HH:MM' (24h) or None"""
    t = text.lower()

    m = re.search(r"\b(\d{1,3})\s*(?:நிமி|மினி)", t)
    if m:
        return (datetime.now() + timedelta(minutes=int(m.group(1)))).strftime("%H:%M")

    m = re.search(r"(?<![:\d])(?<!at )\b(\d{1,3})\s*(minutes?|mins?|hours?|hrs?)\b", t)
    if m:
        amount = int(m.group(1))
        delta = timedelta(hours=amount) if m.group(2).startswith("h") else timedelta(minutes=amount)
        return (datetime.now() + delta).strftime("%H:%M")

    m = re.search(r"\b(\d{1,2})(?::(\d{2}))?\s*(a\.?m\.?|p\.?m\.?)?(?!\w)", t)
    if not m:
        return None
    hour = int(m.group(1))
    minute = int(m.group(2)) if m.group(2) else 0
    meridiem = (m.group(3) or "").replace(".", "")

    if minute > 59:
        return None
    if meridiem:
        if hour < 1 or hour > 12:
            return None
        if meridiem == "pm" and hour != 12:
            hour += 12
        if meridiem == "am" and hour == 12:
            hour = 0
    elif hour > 23:
        return None
    elif 1 <= hour <= 12:
        # No am/pm: use words like மாலை / night
        if _has_word(t, ("இரவு", "night", "tonight")):
            hour = 0 if hour == 12 else (hour + 12 if hour >= 5 else hour)
        elif _has_word(t, ("மாலை", "evening", "afternoon")):
            hour = hour + 12 if hour < 12 else hour
        elif _has_word(t, ("மதியம்",)):
            hour = hour + 12 if hour <= 5 else hour
        elif _has_word(t, ("காலை", "morning")):
            hour = 0 if hour == 12 else hour
    return f"{hour:02d}:{minute:02d}"


def _pretty(hhmm):
    return datetime.strptime(hhmm, "%H:%M").strftime("%I:%M %p")


def handle_alarm(intent, text, lang):
    with _alarm_lock:
        alarms = _load_alarms()

        if intent == "alarm_set":
            t = _extract_alarm_time(text)
            if not t:
                return _msg(lang,
                            "எந்த நேரத்திற்கு அலாரம் வைக்க வேண்டும்? உதாரணமாக காலை 6:30 என்று சொல்லுங்கள்.",
                            "What time should I set the alarm for? For example, say 6:30 AM.")
            if t not in alarms:
                alarms.append(t)
                _save_alarms(alarms)
            return _msg(lang, f"{_pretty(t)} மணிக்கு அலாரம் அமைக்கப்பட்டது.",
                        f"Alarm set for {_pretty(t)}.")

        if intent == "alarm_query":
            if not alarms:
                return _msg(lang, "தற்போது எந்த அலாரமும் அமைக்கப்படவில்லை.",
                            "You have no active alarms.")
            joined = ", ".join(_pretty(a) for a in alarms)
            return _msg(lang, f"உங்கள் அலாரங்கள்: {joined}.",
                        f"Your active alarms are set for: {joined}.")

        if intent == "alarm_remove":
            if not alarms:
                return _msg(lang, "நீக்குவதற்கு எந்த அலாரமும் இல்லை.",
                            "There are no alarms to remove.")
            if re.search(r"\ball\b", text.lower()) or any(w in text for w in ("எல்லா", "அனைத்து")):
                _save_alarms([])
                return _msg(lang, "அனைத்து அலாரங்களும் நீக்கப்பட்டன.", "All alarms removed.")
            t = _extract_alarm_time(text)
            if t and t in alarms:
                alarms.remove(t)
                _save_alarms(alarms)
                return _msg(lang, f"{_pretty(t)} அலாரம் நீக்கப்பட்டது.",
                            f"Alarm for {_pretty(t)} removed.")
            if t:  # asked for a specific time that doesn't exist: delete nothing
                return _msg(lang, f"{_pretty(t)} மணிக்கு அலாரம் இல்லை.",
                            f"There is no alarm for {_pretty(t)}.")
            removed = alarms.pop()
            _save_alarms(alarms)
            return _msg(lang, f"கடைசியாக இருந்த {_pretty(removed)} அலாரம் நீக்கப்பட்டது.",
                        f"Removed your latest alarm for {_pretty(removed)}.")
    return None


_watcher_started = False


def _ring(hhmm):
    print(f"\n[ALARM] {_pretty(hhmm)}")
    try:
        import winsound
        for _ in range(5):
            winsound.Beep(1000, 500)
            time.sleep(0.3)
    except Exception:
        pass


def _watch_alarms():
    while True:
        now = datetime.now().strftime("%H:%M")
        with _alarm_lock:
            alarms = _load_alarms()
            if now in alarms:
                alarms.remove(now)
                _save_alarms(alarms)
                threading.Thread(target=_ring, args=(now,), daemon=True).start()
        time.sleep(20)


def start_alarm_watcher():
    """Call once when the application starts."""
    global _watcher_started
    if not _watcher_started:
        threading.Thread(target=_watch_alarms, daemon=True).start()
        _watcher_started = True


# ==========================================
# 3B. OPEN APPS & WEBSITES
# ==========================================
WEBSITES = {
    "youtube": ("YouTube", "https://www.youtube.com"),
    "you tube": ("YouTube", "https://www.youtube.com"),
    "யூடியூப்": ("YouTube", "https://www.youtube.com"),
    "google": ("Google", "https://www.google.com"),
    "கூகுள்": ("Google", "https://www.google.com"),
    "gmail": ("Gmail", "https://mail.google.com"),
    "github": ("GitHub", "https://github.com"),
    "linkedin": ("LinkedIn", "https://www.linkedin.com"),
    "whatsapp": ("WhatsApp Web", "https://web.whatsapp.com"),
}

WINDOWS_APPS = {
    "chrome": ("Google Chrome", "startfile", "chrome"),
    "குரோம்": ("Google Chrome", "startfile", "chrome"),
    "browser": ("Google Chrome", "startfile", "chrome"),

    "vs code": ("VS Code", "exec", ["cmd.exe", "/c", "code"]),
    "vscode": ("VS Code", "exec", ["cmd.exe", "/c", "code"]),

    "notepad": ("Notepad", "exec", ["notepad.exe"]),
    "calculator": ("Calculator", "exec", ["calc.exe"]),
    "calc": ("Calculator", "exec", ["calc.exe"]),

    "terminal": ("Command Prompt", "exec", ["cmd.exe"]),
    "cmd": ("Command Prompt", "exec", ["cmd.exe"]),

    "explorer": ("File Explorer", "exec", ["explorer.exe"]),
    "file manager": ("File Explorer", "exec", ["explorer.exe"]),

    "settings": ("Settings", "startfile", "ms-settings:"),
    "task manager": ("Task Manager", "exec", ["taskmgr.exe"]),
    "paint": ("Paint", "exec", ["mspaint.exe"]),

    "camera": ("Camera", "startfile", "microsoft.windows.camera:"),

    "claude": ("Claude", "startfile", r"shell:AppsFolder\Claude_pzs8sxrjxfjjc!Claude"),
    "க்ளாட்": ("Claude", "startfile", r"shell:AppsFolder\Claude_pzs8sxrjxfjjc!Claude"),

    "chatgpt": ("ChatGPT", "startfile", r"shell:AppsFolder\OpenAI.Codex_2p2nqsd0c76g0!App"),
    "chat gpt": ("ChatGPT", "startfile", r"shell:AppsFolder\OpenAI.Codex_2p2nqsd0c76g0!App"),
}


def _extract_youtube_query(t):
    """Extract search query from any YouTube play/search phrase (English or Tamil)."""
    if not _has_word(t, ("youtube", "you tube", "யூடியூப்", "யூடியூபில்")):
        return None

    q = t.strip(" ?.!")
    q = re.sub(r"\b(?:open|launch|start)\s+you\s?tube\b", " ", q)
    q = re.sub(r"\b(?:on|in|from|to|at)\s+you\s?tube\b", " ", q)
    q = re.sub(r"\byou\s?tube\b", " ", q)
    q = re.sub(r"(?:யூடியூபில்|யூடியூப்)\s*(?:திற|ஓபன்)?", " ", q)

    q = re.sub(r"^(?:please|and|play|search|find|watch|show|for|to)\b\s*", "", q).strip()
    q = re.sub(r"^(?:please|and|play|search|find|watch|show|for|to)\b\s*", "", q).strip()
    q = re.sub(r"\s*\b(?:play|search|find|watch|show|please)\b$", "", q).strip()
    q = re.sub(r"\s*(?:போடு|தேடு|இயக்கு|திற|ஓபன்)$", "", q).strip()
    q = re.sub(r"\s+", " ", q).strip(" ?.!")

    return q if q else None


def handle_open(text, lang):
    t = text.lower().strip()
    t = t.replace("google chrome", "chrome")  # else the Google website matches first

    # 1. Any YouTube search/play request
    yt_query = _extract_youtube_query(t)
    if yt_query:
        url = "https://www.youtube.com/results?search_query=" + quote_plus(yt_query)
        webbrowser.open(url)
        return _msg(lang,
                    f"யூடியூபில் {yt_query} தேடப்படுகிறது.",
                    f"Searching {yt_query} on YouTube.")

    # 2. Websites
    for key, (label, url) in WEBSITES.items():
        if _has_word(t, (key,)):
            webbrowser.open(url)
            return _msg(lang, f"{label} திறக்கப்படுகிறது.", f"Opening {label}.")

    # 3. Windows applications
    for key, (label, method, command) in WINDOWS_APPS.items():
        if _has_word(t, (key,)):
            try:
                if method == "exec":
                    subprocess.Popen(command, shell=False)
                elif method == "startfile":
                    os.startfile(command)
                return _msg(lang, f"{label} திறக்கப்படுகிறது.", f"Opening {label}.")
            except Exception as e:
                print(f"[Open App Error -> {label}]: {e}")
                return _msg(lang, f"மன்னிக்கவும், {label} திறக்க முடியவில்லை.",
                            f"Sorry, I couldn't open {label}.")

    return _msg(lang,
                "எந்த செயலி அல்லது இணையதளத்தைத் திறக்க வேண்டும்?",
                "Which app or website would you like me to open?")


# ==========================================
# 4. KEYWORD OVERRIDE (OBVIOUS COMMANDS)
# ==========================================
def _override_system_intent(text, intent, score):
    """Catch obvious alarm/open/volume/math commands even if SVM confidence is low."""
    t = text.lower()

    # Alarm
    if _has_word(t, ("alarm", "alarms", "அலாரம்", "அழாரம்", "அலார்ம்")):
         if _has_word(t, ("remove", "delete", "cancel", "நீக்கு", "ரத்து")):
                return "alarm_remove", RULE_SCORE
         if _has_word(t, ("check", "show", "list", "what", "என்ன", "பார்", "சரிபார்")):
                return "alarm_query", RULE_SCORE
         if _has_word(t, ("set", "wake", "in", "வை", "அமை", "செட்")):
                return "alarm_set", RULE_SCORE

    # YouTube search/play (with verb OR "<query> on/in youtube", ignoring general questions)
    if _has_word(t, ("youtube", "you tube", "யூடியூப்", "யூடியூபில்")):
        is_question = re.match(r"^(?:what|who|why|how|when|where|is|are|can|does|do)\b", t.strip())
        has_yt_verb = _has_word(t, ("open", "launch", "start", "play", "search", "find", "watch",
                                    "திற", "ஓபன்", "போடு", "தேடு", "இயக்கு"))
        has_yt_prep = re.search(r"\b(?:on|in|from)\s+you\s?tube\b|யூடியூபில்", t)
        if not is_question and (has_yt_verb or has_yt_prep):
            return "open_app", RULE_SCORE

    # Open apps & websites
    if _has_word(t, ("open", "launch", "start", "திற", "ஓபன்")):
        all_targets = tuple(WEBSITES.keys()) + tuple(WINDOWS_APPS.keys())
        if _has_word(t, all_targets):
            return "open_app", RULE_SCORE

    # Volume
    if _has_word(t, ("volume", "sound", "mute", "unmute", "ஒலி", "சத்தம்")):
        if _has_word(t, ("mute", "unmute", "silence", "நிறுத்து", "அமைதி")):
            return "audio_volume_mute", RULE_SCORE
        if _has_word(t, ("up", "increase", "raise", "louder", "higher",
                         "அதிகரி", "ஏத்து", "கூட்டு", "பெருக்கு", "உயர்த்")):
            return "audio_volume_up", RULE_SCORE
        if _has_word(t, ("down", "decrease", "reduce", "lower", "quieter",
                         "குறை", "இறக்கு", "கம்மி")):
            return "audio_volume_down", RULE_SCORE
        if re.search(r"\b\d{1,3}\b", t):
            return "audio_volume_other", RULE_SCORE

    # Math expressions (e.g., "33 add 3", "10 * 5", "100 கூட்டல் 50")
    math_pattern = (
        r"\b\d+(?:\.\d+)?\s*"
        r"(?:\+|\-|\*|\/|%|plus|add|minus|times|into|x|multiplied by|divided by|divide by|"
        r"கூட்டல்|கழித்தல்|பெருக்கல்|வகுத்தல்)\s*"
        r"\d+(?:\.\d+)?\b"
    )
    if re.search(math_pattern, t) and not re.search(r"\b\d{1,2}-\d{1,2}-\d{2,4}\b", t):
        return "qa_maths", RULE_SCORE

    return intent, score


# ==========================================
# 5. LLM FALLBACK & ROUTER
# ==========================================
def is_greeting(text):
    return text.strip().lower().strip("!.?, ") in GREETINGS


def _resolve_lang(text):
    return "ta" if any("\u0B80" <= ch <= "\u0BFF" for ch in text) else "en"


def _save_to_history(user_text, assistant_text):
    CHAT_HISTORY.append(types.Content(role="user", parts=[types.Part.from_text(text=user_text)]))
    CHAT_HISTORY.append(types.Content(role="model", parts=[types.Part.from_text(text=assistant_text)]))
    if len(CHAT_HISTORY) > MAX_HISTORY_MESSAGES:
        del CHAT_HISTORY[:-MAX_HISTORY_MESSAGES]

_rag_lock = threading.Lock()
_rag_data = None

NOTES_KEYWORDS = (
    "my notes", "in notes", "from notes", "notes", "pdf", "pdfs",
    "document", "documents", "uploaded", "study guide", "notes la",
    "நோட்ஸ்", "ஆவணம்", "பிடிஎஃப்",
)


def _is_notes_query(text):
    return _has_word(text.lower(), NOTES_KEYWORDS)


def _try_rag(text, lang):
    """Returns RAG answer with sources, or None if not found / unavailable."""
    global _rag_data

    # Tamil-script question usually won't match English embeddings -> skip to Gemini
    if lang == "ta" and not _is_notes_query(text):
        return None

    try:
        with _rag_lock:
            if _rag_data is None:
                model = load_model()
                chunks, vectors = build_index(model)
                _rag_data = (model, chunks, vectors)

            model, chunks, vectors = _rag_data
            if not chunks:
                return None

            reply, sources = rag_answer(text, model, chunks, vectors)

        if not sources:
            return None

        src_text = "\n".join(f"Source: {file}, page {page}" for file, page in sources)
        return f"{reply}\n{src_text}"
    except Exception as e:
        print(f"[RAG Error]: {e}")
        if _is_notes_query(text):
            return _msg(lang, "நோட்ஸ் தேட முடியவில்லை.",
                        "I couldn't search your notes. Is Ollama running?")
        return None

def ask_llm(text, lang):
    if not gemini_client:
        return _msg(lang, "மன்னிக்கவும், LLM API key அமைக்கப்படவில்லை.",
                    "Sorry, the LLM API key is not configured yet.")

    lang_rule = ("Reply strictly in natural spoken Tamil script." if lang == "ta"
                 else "Reply strictly in natural spoken English.")
    conversation = CHAT_HISTORY + [
        types.Content(role="user", parts=[types.Part.from_text(text=text)])
    ]
    try:
        response = gemini_client.models.generate_content(
            model=GEMINI_MODEL,
            contents=conversation,
            config=types.GenerateContentConfig(
                system_instruction=(
                    "You are a helpful bilingual AI voice assistant with conversation memory. "
                    f"{lang_rule} Keep answers concise (2 to 3 short sentences) "
                    "and plain text only without markdown, asterisks, or bullet points. "
                    "You cannot control the device, volume, alarms, or apps. "
                    "Never say you performed an action. If asked to do one, say you couldn't do it."
                ),
                max_output_tokens=150,
                temperature=0.5,
            ),
        )
        reply = (response.text or "").strip()
        if not reply:
            raise ValueError("empty reply")
        _save_to_history(text, reply)
        return reply
    except Exception as e:
        print(f"[LLM Error]: {e}")
        return _msg(lang, "மன்னிக்கவும், இப்போது பதில் பெற முடியவில்லை.",
                    "Sorry, I couldn't fetch an answer right now.")


# ---------- Safety confirmation ----------
_pending = None  # (intent, original_text, lang) waiting for yes/no
YES_WORDS = {"yes", "yes please", "confirm", "ஆம்", "ஆமா", "ஆமாம்"}
NO_WORDS = {"no", "cancel", "இல்லை", "வேண்டாம்"}


_retried = False


def _check_pending(text):
    """Handle the reply to a confirmation question."""
    global _pending, _retried
    if _pending is None:
        return None
    intent, original, lang = _pending
    word = text.lower().strip(" .!?,")

    if word not in YES_WORDS | NO_WORDS and not _retried:  # ask once more
        _retried = True
        return _msg(lang, "ஆம் அல்லது இல்லை என்று சொல்லுங்கள்.",
                    "Please say yes or no."), intent, 9.99

    _pending, _retried = None, False
    if word in YES_WORDS:
        return handle_alarm(intent, original, lang), intent, 9.99
    if word in NO_WORDS:
        return _msg(lang, "சரி, ரத்து செய்யப்பட்டது.", "Okay, cancelled."), intent, 9.99
    return None  # not an answer: cancel and treat as a normal command


def respond(text, language=None):
    """Returns (reply, intent, score). Language is auto-detected from text."""
    # Whisper often misspells "YouTube" in Tamil
    text = re.sub(r"யூ\s?(?:ட்|டு)\S*", "யூடியூப்", text)
    lang = _resolve_lang(text)

    confirmed = _check_pending(text)
    if confirmed:
        return confirmed

    if is_greeting(text):
        reply = STATIC_REPLIES[lang]["general_greet"]
        _save_to_history(text, reply)
        return reply, "general_greet", 9.99

    intent, score = predict_intent(text)
    intent, score = _override_system_intent(text, intent, score)

    if intent in ACTION_INTENTS and score < ACTION_MIN_SCORE:
        reply = _msg(lang, "மன்னிக்கவும், மீண்டும் சொல்லுங்கள்.",
                     "Sorry, could you say that again?")
        return reply, intent, score

    if intent == "open_app":
        reply = handle_open(text, lang)
        _save_to_history(text, reply)
        return reply, intent, score

    if intent in ("datetime_query", "datetime_convert"):
        reply = handle_datetime(intent, lang)
        _save_to_history(text, reply)
        return reply, intent, score

    if intent == "qa_maths":
        math_reply = handle_math(text, lang)
        if math_reply:
            _save_to_history(text, math_reply)
            return math_reply, intent, score

    if intent in ("audio_volume_up", "audio_volume_down", "audio_volume_mute", "audio_volume_other"):
        reply = handle_volume(intent, text, lang)
        _save_to_history(text, reply)
        return reply, intent, score

    if intent == "alarm_remove" and _load_alarms():
        global _pending
        _pending = (intent, text, lang)
        reply = _msg(lang, "அலாரத்தை நீக்கவா? ஆம் அல்லது இல்லை என்று சொல்லுங்கள்.",
                     "Delete the alarm? Say yes or no.")
        return reply, intent, score

    if intent in ("alarm_set", "alarm_query", "alarm_remove"):
        reply = handle_alarm(intent, text, lang)
        _save_to_history(text, reply)
        return reply, intent, score

    if intent in STATIC_REPLIES[lang]:
        reply = STATIC_REPLIES[lang][intent]
        _save_to_history(text, reply)
        return reply, intent, score
    explicit_notes = _is_notes_query(text)
    rag_reply = _try_rag(text, lang)

    if rag_reply:
        return rag_reply, f"{intent} -> rag", score

    if explicit_notes:
        reply = _msg(
            lang,
            "பதிவேற்றிய ஆவணங்களில் இந்தத் தகவல் இல்லை.",
            "Information not found in uploaded documents.",
        )
        return reply, f"{intent} -> rag_miss", score

    return ask_llm(text, lang), f"{intent} -> llm", score


if __name__ == "__main__":
    start_alarm_watcher()
    print("Text test mode. Type 'exit' to stop.")
    while True:
        s = input("you: ").strip()
        if s.lower() == "exit":
            break
        if s:
            r, i, sc = respond(s)
            print(f"[{i}, {sc:.2f}]\nAssistant: {r}\n" + "-" * 40)
