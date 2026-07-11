import streamlit as st
import time
import io
import wave
import base64
import yagmail
import numpy as np
import speech_recognition as sr
from langchain_ollama import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from streamlit_mic_recorder import mic_recorder
from pypdf import PdfReader
from pydub import AudioSegment
from dotenv import load_dotenv
import os

from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer
)
from reportlab.lib.styles import getSampleStyleSheet


# ================= PAGE CONFIG =================

st.set_page_config(
    page_title="Nexoria — Local AI",
    page_icon="✦",
    layout="wide"
)


# ================= LOAD ENV =================

load_dotenv()

EMAIL = os.getenv("EMAIL")
PASSWORD = os.getenv("APP_PASSWORD")


# ================= SOUND EFFECTS =================
# Streamlit can't play a system beep, so we generate a short tone
# in memory and embed it as a hidden auto-playing <audio> tag.

def _generate_tone_bytes(frequency=880, duration=0.15, volume=0.4, fs=44100):

    t = np.linspace(0, duration, int(fs * duration), False)

    tone = np.sin(frequency * t * 2 * np.pi)

    audio_data = (tone * volume * 32767).astype(np.int16)

    buf = io.BytesIO()

    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(fs)
        wf.writeframes(audio_data.tobytes())

    buf.seek(0)

    return buf.read()


def play_sound(frequency=880, duration=0.15, volume=0.4):

    try:

        audio_bytes = _generate_tone_bytes(frequency, duration, volume)

        b64 = base64.b64encode(audio_bytes).decode()

        st.markdown(
            f"""
            <audio autoplay="true" style="display:none">
            <source src="data:audio/wav;base64,{b64}" type="audio/wav">
            </audio>
            """,
            unsafe_allow_html=True
        )

    except Exception:
        # Sound is a nice-to-have, never break the app over it
        pass


def sound_recording_done():
    play_sound(660, 0.10)
    play_sound(880, 0.10)


def sound_response_ready():
    play_sound(880, 0.12)


def sound_success():
    play_sound(1046, 0.10)


def sound_error():
    play_sound(220, 0.25)


# ================= PDF FUNCTION =================

def create_pdf(history):

    pdf_file = "chat_history.pdf"

    doc = SimpleDocTemplate(pdf_file)

    styles = getSampleStyleSheet()

    content = []

    for role, msg in history:

        text = f"<b>{role}:</b> {msg}"

        content.append(
            Paragraph(text, styles["Normal"])
        )

        content.append(Spacer(1, 10))

    doc.build(content)

    return pdf_file


# ================= EMAIL SETUP (LAZY) =================
# Connecting at import time crashed the whole app if credentials were
# missing or wrong. Now we only connect when the user actually sends one.

_yag = None


def get_yagmail():

    global _yag

    if _yag is None:

        if not EMAIL or not PASSWORD:
            raise RuntimeError(
                "EMAIL or APP_PASSWORD is missing from your .env file."
            )

        _yag = yagmail.SMTP(EMAIL, PASSWORD)

    return _yag


# ================= SESSION STATE =================

if "history" not in st.session_state:
    st.session_state.history = []

if "count" not in st.session_state:
    st.session_state.count = 0

if "start_time" not in st.session_state:
    st.session_state.start_time = time.time()

if "reminded" not in st.session_state:
    st.session_state.reminded = False

if "dark" not in st.session_state:
    st.session_state.dark = False

if "last_audio_id" not in st.session_state:
    st.session_state.last_audio_id = None


# ================= SIDEBAR =================

with st.sidebar:

    st.title("⚙️ Settings")

    # ================= MODEL SWITCHER =================

    model_option = st.selectbox(
        "🧠 Choose AI Model",
        ["tinyllama", "llama3", "mistral"]
    )

    st.session_state.dark = st.toggle("🌙 Dark Mode")

    st.divider()

    # ================= EMAIL SETTINGS =================

    st.subheader("📧 Email")

    receiver = st.text_input(
        "Recipient email",
        value=os.getenv("RECEIVER_EMAIL", "")
    )

    if not EMAIL or not PASSWORD:
        st.warning("EMAIL / APP_PASSWORD not set in .env — email sending is disabled.")

    st.divider()

    # ================= FILE UPLOAD =================

    st.subheader("📄 Upload File")

    uploaded_file = st.file_uploader(
        "Upload PDF or TXT",
        type=["pdf", "txt"]
    )

    file_text = ""

    if uploaded_file:

        try:

            if uploaded_file.type == "text/plain":

                file_text = uploaded_file.read().decode("utf-8")

            elif uploaded_file.type == "application/pdf":

                pdf_reader = PdfReader(uploaded_file)

                for page in pdf_reader.pages:

                    text = page.extract_text()

                    if text:
                        file_text += text

            st.success("✅ File uploaded!")

            with st.expander("📖 Preview"):
                st.write(file_text[:2000] if file_text else "(No extractable text found)")

        except Exception as e:
            st.error(f"❌ Could not read file: {e}")

    st.divider()

    # ================= SAVE CHAT =================

    if st.button("💾 Save Chat"):

        with open("chat.txt", "w", encoding="utf-8") as f:

            for role, msg in st.session_state.history:
                f.write(f"{role}: {msg}\n")

        st.success("Saved!")

    # ================= LOAD CHAT =================

    if st.button("📂 Load Chat"):

        try:

            with open("chat.txt", "r", encoding="utf-8") as f:
                lines = f.readlines()

            st.session_state.history = []

            for line in lines:

                if ":" in line:

                    role, msg = line.split(":", 1)

                    st.session_state.history.append(
                        (role.strip(), msg.strip())
                    )

            st.success("Loaded!")

        except FileNotFoundError:
            st.error("No saved chat found yet.")

        except Exception as e:
            st.error(f"Error: {e}")

    # ================= CLEAR SAVED CHAT =================

    if st.button("🗑 Clear Saved Chat"):

        open("chat.txt", "w").close()

        st.success("Saved chat deleted!")

    st.divider()

    # ================= CHAT HISTORY =================

    st.subheader("💬 Chat History")

    if st.session_state.history:

        for role, msg in st.session_state.history[-10:]:
            st.write(f"**{role}:** {msg}")

    else:
        st.info("No chat yet")


# ================= MODEL =================

model = OllamaLLM(model=model_option)

template = """
Answer the question below.

Conversation History:
{context}

Question:
{question}

Answer:
"""

prompt = ChatPromptTemplate.from_template(template)

chain = prompt | model


# ================= DARK MODE =================

if st.session_state.dark:

    st.markdown("""
    <style>
    .stApp {
        background-color: #0e1117;
        color: white;
    }
    </style>
    """, unsafe_allow_html=True)


# ================= APP BRANDING =================

APP_NAME = "Nexoria"
APP_TAGLINE = "Your private, local AI companion"


# ================= CUSTOM THEME CSS =================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Poppins', sans-serif;
}

:root {
    --nx-primary: #7C3AED;
    --nx-secondary: #06B6D4;
    --nx-accent: #F472B6;
    --nx-dark: #12121F;
}

/* ---- Hero header ---- */

.nx-hero {
    position: relative;
    overflow: hidden;
    padding: 28px 32px;
    border-radius: 20px;
    margin-bottom: 22px;
    background: linear-gradient(120deg, #1E1B3A 0%, #2D1B4E 45%, #12384A 100%);
    box-shadow: 0 10px 30px rgba(124, 58, 237, 0.25);
}

.nx-hero::before {
    content: "";
    position: absolute;
    width: 220px;
    height: 220px;
    top: -90px;
    right: -60px;
    border-radius: 50%;
    background: radial-gradient(circle, rgba(103, 232, 249, 0.35), transparent 70%);
    pointer-events: none;
}

.nx-hero::after {
    content: "";
    position: absolute;
    width: 260px;
    height: 260px;
    bottom: -140px;
    left: 10%;
    border-radius: 50%;
    background: radial-gradient(circle, rgba(244, 114, 182, 0.25), transparent 70%);
    pointer-events: none;
}

.nx-hero h1, .nx-hero p, .nx-hero .badge {
    position: relative;
    z-index: 1;
}

.nx-hero h1 {
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 700;
    font-size: 2.6rem;
    margin: 0;
    background: linear-gradient(90deg, #C4B5FD, #67E8F9, #F9A8D4);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    letter-spacing: -1px;
}

.nx-hero p {
    color: #B9B9D6;
    font-size: 1.05rem;
    margin-top: 6px;
    margin-bottom: 0;
    font-weight: 400;
}

/* ---- Badges ---- */

.badge {
    display: inline-block;
    padding: 6px 16px;
    border-radius: 999px;
    background: rgba(255,255,255,0.08);
    border: 1px solid rgba(196, 181, 253, 0.4);
    color: #E0DFFF;
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.3px;
    margin-right: 10px;
    margin-top: 14px;
    backdrop-filter: blur(4px);
}

/* ---- Buttons ---- */

.stButton button {
    border-radius: 12px;
    font-weight: 600;
    border: none;
    background: linear-gradient(90deg, var(--nx-primary), var(--nx-secondary));
    color: white;
    transition: transform 0.15s ease, box-shadow 0.15s ease;
}

.stButton button:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 18px rgba(124, 58, 237, 0.35);
    color: white;
}

/* ---- Chat bubbles ---- */

[data-testid="stChatMessage"] {
    border-radius: 18px;
    padding: 14px 16px;
    margin-bottom: 14px;
    box-shadow: 0px 2px 10px rgba(0,0,0,0.08);
    font-size: 1.02rem;
}

[data-testid="stChatMessage"]:has([aria-label="user avatar"]) {
    background: linear-gradient(135deg, rgba(124, 58, 237, 0.12), rgba(6, 182, 212, 0.08));
}

/* ---- Metric ---- */

[data-testid="stMetricValue"] {
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 700;
    color: var(--nx-primary);
    font-size: 2.1rem;
}

[data-testid="stMetricLabel"] {
    font-weight: 600;
    color: #6B6B8D;
}

/* ---- Sidebar ---- */

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #17172B 0%, #1F1B33 100%);
}

[data-testid="stSidebar"] * {
    color: #E4E2F5 !important;
}

[data-testid="stSidebar"] input, [data-testid="stSidebar"] textarea {
    color: #12121F !important;
}

/* ---- Chat input ---- */

[data-testid="stChatInput"] {
    border-radius: 14px;
}

/* ---- Alerts (info/success/warning/error) ---- */

[data-testid="stAlert"] {
    border-radius: 14px;
    border: 1px solid rgba(124, 58, 237, 0.25);
    font-weight: 500;
}

/* ---- File uploader ---- */

[data-testid="stFileUploader"] section {
    border-radius: 14px;
    border: 1.5px dashed rgba(124, 58, 237, 0.5);
    background: rgba(124, 58, 237, 0.05);
}

[data-testid="stFileUploader"] button {
    border-radius: 10px;
    background: linear-gradient(90deg, var(--nx-primary), var(--nx-secondary));
    color: white;
    border: none;
}

/* ---- Divider ---- */

hr {
    border-color: rgba(124, 58, 237, 0.2) !important;
}

/* ---- Empty chat placeholder ---- */

.nx-empty {
    text-align: center;
    padding: 50px 20px;
    color: #9A97B8;
}

.nx-empty .nx-empty-icon {
    font-size: 2.6rem;
    margin-bottom: 10px;
    display: block;
}

</style>
""", unsafe_allow_html=True)


# ================= HEADER =================

st.markdown(
    f"""
    <div class="nx-hero">
        <h1>✦ {APP_NAME}</h1>
        <p>{APP_TAGLINE} — powered by Ollama</p>
        <span class="badge">🧠 Model: {model_option}</span>
        <span class="badge">⏰ Auto-reminder active</span>
        <span class="badge">🔒 100% Local & Private</span>
    </div>
    """,
    unsafe_allow_html=True
)

col1, col2 = st.columns(2)

with col1:
    st.metric("📨 Total Messages", st.session_state.count)

with col2:
    st.info("🎙️ Voice input ready — click the mic below to speak")


# ================= AVATARS =================

AVATARS = {
    "user": "🧑",
    "assistant": "✨"
}


# ================= CHAT DISPLAY =================

if not st.session_state.history:

    st.markdown(
        """
        <div class="nx-empty">
            <span class="nx-empty-icon">💬✦</span>
            Start the conversation — type a message or use your voice below.
        </div>
        """,
        unsafe_allow_html=True
    )

for role, msg in st.session_state.history:

    with st.chat_message(role, avatar=AVATARS.get(role)):
        st.write(msg)


# ================= VOICE INPUT =================

audio = mic_recorder(
    start_prompt="🎤 Start Recording",
    stop_prompt="⏹ Stop Recording",
    key="mic"
)

voice_text = ""

if audio and audio.get("id") != st.session_state.last_audio_id:

    st.session_state.last_audio_id = audio.get("id")

    try:

        st.audio(audio["bytes"])

        audio_bytes = io.BytesIO(audio["bytes"])

        sound = AudioSegment.from_file(audio_bytes)

        sound.export("temp.wav", format="wav")

        recognizer = sr.Recognizer()

        with sr.AudioFile("temp.wav") as source:

            data = recognizer.record(source)

            voice_text = recognizer.recognize_google(data)

            st.success(f"You said: {voice_text}")

            sound_recording_done()

    except sr.UnknownValueError:
        st.error("❌ Could not understand the audio. Please try again.")
        sound_error()

    except sr.RequestError as e:
        st.error(f"❌ Speech recognition service error: {e}")
        sound_error()

    except FileNotFoundError:
        st.error(
            "❌ Voice processing needs 'ffmpeg' installed and on your PATH "
            "(required by pydub to decode the recording)."
        )
        sound_error()

    except Exception as e:
        st.error(f"Voice Error: {e}")
        sound_error()


# ================= INPUT =================

typed_input = st.chat_input("Type your message...")

user_input = typed_input if typed_input else voice_text


# ================= CHATBOT =================

if user_input:

    st.session_state.history.append(("user", user_input))

    with st.chat_message("user", avatar=AVATARS.get("user")):
        st.write(user_input)

    # ================= MEMORY OPTIMIZATION =================

    MAX_HISTORY = 5

    recent_history = st.session_state.history[-MAX_HISTORY:]

    context = "\n".join(
        [f"{r}: {m}" for r, m in recent_history]
    )

    # ================= FILE CONTEXT =================

    extra_context = ""

    if file_text:

        extra_context = f"""

        Uploaded File Content:

        {file_text[:4000]}
        """

    # ================= THINKING SPINNER =================

    with st.chat_message("assistant", avatar=AVATARS.get("assistant")):

        response_placeholder = st.empty()

        full_response = ""

        try:

            with st.spinner("🤖 Thinking..."):
                stream = chain.stream({
                    "context": context + extra_context,
                    "question": user_input
                })

            for chunk in stream:

                full_response += chunk

                response_placeholder.markdown(full_response)

            sound_response_ready()

        except Exception as e:

            full_response = f"❌ Model error: {e}"

            response_placeholder.error(full_response)

            sound_error()

    st.session_state.history.append(("assistant", full_response))

    st.session_state.count += 1


# ================= BUTTONS =================

col1, col2, col3, col4 = st.columns(4)

# CLEAR CHAT
with col1:

    if st.button("🧹 Clear Chat"):

        st.session_state.history = []
        st.session_state.count = 0
        st.rerun()

# EMAIL
with col2:

    if st.button("📧 Send Email"):

        if not receiver:

            st.error("Please enter a recipient email in the sidebar first.")
            sound_error()

        else:

            content = "\n".join(
                [f"{r}: {m}" for r, m in st.session_state.history]
            )

            try:

                yag = get_yagmail()

                yag.send(receiver, "Chat", content)

                st.success("Email sent!")
                sound_success()

            except Exception as e:

                st.error(f"❌ Email Error: {e}")
                sound_error()

# TXT DOWNLOAD
with col3:

    chat_text = "\n".join(
        [f"{r}: {m}" for r, m in st.session_state.history]
    )

    st.download_button(
        "📄 Download TXT",
        chat_text,
        "chat.txt",
        "text/plain"
    )

# PDF DOWNLOAD
with col4:

    if st.button("📕 Generate PDF"):

        try:

            pdf_path = create_pdf(st.session_state.history)

            with open(pdf_path, "rb") as f:

                st.download_button(
                    "⬇ Download PDF",
                    f,
                    "chat_history.pdf",
                    "application/pdf"
                )

            sound_success()

        except Exception as e:

            st.error(f"❌ PDF Error: {e}")
            sound_error()


# ================= REMINDER =================

elapsed = time.time() - st.session_state.start_time

if elapsed > 180 and not st.session_state.reminded:

    st.toast("⏰ Reminder: Keep working!")

    st.session_state.reminded = True