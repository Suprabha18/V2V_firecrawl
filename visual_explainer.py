from flask import Flask, jsonify, send_from_directory, Response
from flask_cors import CORS
from dotenv import load_dotenv
from openai import OpenAI
from PIL import Image, ImageTk

import requests
import speech_recognition as sr
import pyaudio
import audioop
import threading
import time
import os
import json
import io
import wave
import uuid
import queue

import tkinter as tk

from concurrent.futures import ThreadPoolExecutor, as_completed


# ============================================================
# VOICE2VISION — HANDS-FREE VISUAL EXPLAINER
# ============================================================

load_dotenv()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = Flask(
    __name__,
    static_folder=BASE_DIR
)

CORS(app)


# ============================================================
# CLIENTS
# ============================================================

client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY")
)

http_session = requests.Session()

http_session.headers.update({
    "User-Agent": "Voice2Vision-VisualExplainer/1.0"
})


# ============================================================
# AUDIO CONFIGURATION
# ============================================================

CHANNELS = 1
CHUNK = 1024
PREFERRED_RATE = 16000

CALIBRATION_SECONDS = 2.0
SILENCE_SECONDS = 1.2
MIN_SPEECH_SECONDS = 0.35
PRE_SPEECH_SECONDS = 0.35
MAX_SPEECH_SECONDS = 15.0


# ============================================================
# VISUAL CONFIGURATION
# ============================================================

VISUAL_TIMEOUT = 5.5

MAX_IMAGE_CANDIDATES = 5

# Image download timeout
IMAGE_DOWNLOAD_TIMEOUT = 8

# Firecrawl image-search timeout
FIRECRAWL_TIMEOUT = 15


# ============================================================
# SPEECH RECOGNIZER
# ============================================================

recognizer = sr.Recognizer()

recognizer.dynamic_energy_threshold = True
recognizer.energy_threshold = 300
recognizer.pause_threshold = 0.8
recognizer.phrase_threshold = 0.2
recognizer.non_speaking_duration = 0.5


# ============================================================
# APPLICATION STATE
# ============================================================

assistant_active = False

stop_event = threading.Event()

voice_thread = None

state_lock = threading.Lock()

transcription_lock = threading.Lock()


# ============================================================
# CONTEXT
# ============================================================

context_buffer = []

context_lock = threading.Lock()

MAX_CONTEXT = 4


# ============================================================
# IMAGE DOWNLOAD WORKERS
# ============================================================

fetch_pool = ThreadPoolExecutor(
    max_workers=6
)


# ============================================================
# TKINTER VISUAL WINDOW
# ============================================================

visual_queue = queue.Queue()

visual_gui_thread = None

visual_gui_ready = threading.Event()

visual_gui_stop = threading.Event()


# ============================================================
# UI LIVE STATE
# ============================================================

ui_state = {
    "active": False,
    "status": "Ready — microphone is inactive.",
    "heard": "",
    "transcription": "",
    "topic": "",
    "query": "",
    "explanation": "",
    "key_points": [],
    "examples": []
}

ui_clients = []

ui_clients_lock = threading.Lock()


# ============================================================
# AI PROMPT
# ============================================================

SYSTEM_PROMPT = """
You are the visual understanding engine for
Voice2Vision's Hands-Free Visual Explainer.

The user speaks naturally.

Your job is to determine whether the LATEST speech
contains a concrete or conceptual subject that would
benefit from a visual explanation.

Use previous context only to understand what the latest
speech refers to.

Do NOT create a visual merely because an old topic appeared
in previous context.

SKIP ONLY:

1. filler or disfluency
2. greetings or sign-offs
3. presentation logistics
4. unrelated side conversation
5. pure acknowledgement with no new subject

If the latest speech contains a useful visual subject,
return JSON containing:

- skip: false
- query: a 2-6 word image-search query
- title: short display title
- explanation: a detailed but easy-to-understand explanation
  of approximately 7-10 sentences
- key_points: exactly 3-4 short educational bullet points
- examples: 1-2 simple real-world or practical examples when
  they genuinely help explain the concept

IMPORTANT FOR THE EXPLANATION:

The explanation must be understandable to someone seeing
the concept for the first time.

Do not merely describe what is visible in the image.

Explain the actual concept represented by the image.

The explanation should cover, when relevant:

1. What the concept/object/process is.
2. What its main components are.
3. How those components are connected.
4. How the process works step by step.
5. What happens at important stages.
6. Why the concept is useful or important.
7. How the image helps the learner understand it.
8. Any important relationship between the components.

Use simple student-friendly language.

Avoid unnecessary technical jargon.
If a technical term is necessary, explain it in simple words.

The explanation should feel like a teacher explaining the
image to a student, not like a short image caption.

KEY POINTS:

Return exactly 3-4 concise bullet points.

Each point should be short and easy to scan.

EXAMPLES:

Provide 1-2 simple examples only when they make the concept
easier to understand.

Examples should be practical and easy to relate to.

If examples are not useful for the particular topic,
return an empty examples list.

Prefer specific subjects.

If a short utterance is a named concept, technology,
place, person, process, object, or identifiable subject,
extract it.

Return ONLY valid JSON.
"""


# ============================================================
# AI PROCESSING
# ============================================================

def ai_process(text):

    global context_buffer

    text = text.strip()

    if not text:
        return None

    with context_lock:

        context_buffer.append(text)

        if len(context_buffer) > MAX_CONTEXT:
            context_buffer.pop(0)

        previous = " | ".join(
            context_buffer[:-1]
        )

    try:

        response = client.chat.completions.create(

            model="gpt-4.1-mini",

            max_tokens=1200,

            messages=[
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT
                },
                {
                    "role": "user",
                    "content": (
                        f"Previous context: {previous}\n\n"
                        f"Latest speech: {text}"
                    )
                }
            ],

            response_format={
                "type": "json_object"
            }
        )

        content = (
            response
            .choices[0]
            .message
            .content
        )

        parsed = json.loads(content)

        if parsed.get("skip") is True:
            return None

        query = parsed.get("query")

        if not query:
            return None

        title = (
            parsed.get("title")
            or query
        )

        explanation = (
            parsed.get("explanation")
            or ""
        )

        key_points = (
            parsed.get("key_points")
            or []
        )

        examples = (
            parsed.get("examples")
            or []
        )

        if not isinstance(key_points, list):
            key_points = []

        if not isinstance(examples, list):
            examples = []

        return {
            "query": str(query),
            "title": str(title),
            "explanation": str(explanation),

            "key_points": [
                str(point)
                for point in key_points[:4]
            ],

            "examples": [
                str(example)
                for example in examples[:2]
            ]
        }

    except Exception as exc:

        print(
            "OpenAI processing error:",
            exc
        )

        return None


# ============================================================
# IMAGE SEARCH — FIRECRAWL
# ============================================================

def search_images(query):
    """Return direct image URLs from Firecrawl's image search results."""
    api_key = os.getenv("FIRECRAWL_API_KEY")

    if not api_key:
        print("Missing FIRECRAWL_API_KEY in .env")
        return []

    try:
        response = http_session.post(
            "https://api.firecrawl.dev/v2/search",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "query": query,
                "sources": ["images"],
                "limit": MAX_IMAGE_CANDIDATES,
                "safe": True,
            },
            timeout=FIRECRAWL_TIMEOUT,
        )
        response.raise_for_status()

        body = response.json()
        result_data = body.get("data", body)
        if not isinstance(result_data, dict):
            print("Unexpected Firecrawl response format.")
            return []

        image_items = result_data.get("images", []) or []
        image_urls = []
        seen = set()

        for item in image_items:
            if not isinstance(item, dict):
                continue

            image_url = (
                item.get("imageUrl")
                or item.get("image_url")
                or item.get("original")
                or item.get("thumbnailUrl")
                or item.get("thumbnail_url")
                or item.get("thumbnail")
            )

            if (
                isinstance(image_url, str)
                and image_url.startswith(("https://", "http://"))
                and image_url not in seen
            ):
                image_urls.append(image_url)
                seen.add(image_url)

        print(f"🔎 Firecrawl image candidates: {len(image_urls)}")
        return image_urls

    except requests.exceptions.Timeout:
        print("Firecrawl image-search request timed out.")
        return []

    except requests.exceptions.RequestException as exc:
        print("Firecrawl request error:", exc)
        return []

    except (ValueError, TypeError) as exc:
        print("Invalid Firecrawl response:", exc)
        return []

    except Exception as exc:
        print("Firecrawl image-search error:", exc)
        return []


# ============================================================
# IMAGE DOWNLOAD
# ============================================================

def _download(url):

    try:

        response = http_session.get(

            url,

            timeout=IMAGE_DOWNLOAD_TIMEOUT,

            allow_redirects=True
        )

        if response.status_code != 200:
            return None

        data = response.content

        if len(data) < 1000:
            return None

        # ----------------------------------------------------
        # IMPORTANT:
        # Verify that the downloaded content is REALLY an image.
        # Some image URLs return HTML pages instead.
        # ----------------------------------------------------

        try:

            image = Image.open(
                io.BytesIO(data)
            )

            image.verify()

        except Exception:

            return None

        return data

    except Exception:

        return None


def get_fast_image(urls):

    candidates = urls[:MAX_IMAGE_CANDIDATES]

    if not candidates:
        return None

    futures = [
        fetch_pool.submit(
            _download,
            url
        )
        for url in candidates
    ]

    try:

        for future in as_completed(
            futures,
            timeout=IMAGE_DOWNLOAD_TIMEOUT + 2
        ):

            try:

                data = future.result()

            except Exception:

                data = None

            if data:

                print(
                    "✅ Valid image downloaded."
                )

                return data

    except Exception:

        pass

    finally:

        for future in futures:
            future.cancel()

    return None


# ============================================================
# TKINTER GUI THREAD
# ============================================================

def start_visual_gui():

    global visual_gui_thread

    if (
        visual_gui_thread is not None
        and visual_gui_thread.is_alive()
    ):
        return

    visual_gui_stop.clear()

    visual_gui_ready.clear()

    visual_gui_thread = threading.Thread(
        target=visual_gui_loop,
        name="Voice2Vision-GUI",
        daemon=True
    )

    visual_gui_thread.start()

    visual_gui_ready.wait(
        timeout=5
    )


# ============================================================
# TKINTER GUI LOOP
# ============================================================

def visual_gui_loop():

    root = None

    try:

        root = tk.Tk()

        root.withdraw()

        root.title(
            "Voice2Vision — Visual Explainer"
        )

        root.attributes(
            "-fullscreen",
            True
        )

        root.attributes(
            "-topmost",
            True
        )

        root.configure(
            bg="#080b12"
        )

        root.bind(
            "<Escape>",
            lambda event:
                hide_visual(root)
        )

        root.protocol(
            "WM_DELETE_WINDOW",
            lambda:
                hide_visual(root)
        )

        # ----------------------------------------------------
        # Main overlay
        # ----------------------------------------------------

        overlay = tk.Frame(
            root,
            bg="#080b12"
        )

        overlay.pack(
            fill="both",
            expand=True
        )

        # ----------------------------------------------------
        # Title
        # ----------------------------------------------------

        title_label = tk.Label(
            overlay,
            text="",
            bg="#080b12",
            fg="white",
            font=(
                "Segoe UI",
                30,
                "bold"
            )
        )

        title_label.pack(
            pady=(35, 18)
        )

        # ----------------------------------------------------
        # Image
        # ----------------------------------------------------

        image_frame = tk.Frame(
            overlay,
            bg="#151b27",
            padx=10,
            pady=10
        )

        image_frame.pack()

        image_label = tk.Label(
            image_frame,
            bg="#151b27",
            cursor="hand2"
        )

        image_label.pack()

        # ----------------------------------------------------
        # Explanation
        # ----------------------------------------------------

        explanation_frame = tk.Frame(
            overlay,
            bg="#080b12"
        )

        explanation_frame.pack(
            fill="x",
            padx=100,
            pady=(20, 0)
        )

        explanation_label = tk.Label(
            explanation_frame,
            text="",
            bg="#080b12",
            fg="#e8edf5",
            font=(
                "Segoe UI",
                15
            ),
            justify="left",
            anchor="w",
            wraplength=1100
        )

        explanation_label.pack(
            fill="x"
        )

        # ----------------------------------------------------
        # Bullet points
        # ----------------------------------------------------

        points_label = tk.Label(
            explanation_frame,
            text="",
            bg="#080b12",
            fg="#aeb9c9",
            font=(
                "Segoe UI",
                13
            ),
            justify="left",
            anchor="w",
            wraplength=1100
        )

        points_label.pack(
            fill="x",
            pady=(12, 0)
        )

        # ----------------------------------------------------
        # Examples
        # ----------------------------------------------------

        examples_label = tk.Label(
            explanation_frame,
            text="",
            bg="#080b12",
            fg="#8fa8c7",
            font=(
                "Segoe UI",
                12
            ),
            justify="left",
            anchor="w",
            wraplength=1100
        )

        examples_label.pack(
            fill="x",
            pady=(10, 0)
        )

        # ----------------------------------------------------
        # Bottom instruction
        # ----------------------------------------------------

        instruction_label = tk.Label(
            overlay,
            text=(
                "Move the mouse over the image "
                "to keep it open"
            ),
            bg="#080b12",
            fg="#69778a",
            font=(
                "Segoe UI",
                11
            )
        )

        instruction_label.pack(
            side="bottom",
            pady=18
        )

        # ----------------------------------------------------
        # GUI state
        # ----------------------------------------------------

        gui_state = {

            "root": root,

            "image_label":
                image_label,

            "title_label":
                title_label,

            "explanation_label":
                explanation_label,

            "points_label":
                points_label,

            "examples_label":
                examples_label,

            "instruction_label":
                instruction_label,

            "photo":
                None,

            "close_job":
                None,

            "visible":
                False
        }

        image_label.bind(
            "<Enter>",
            lambda event:
                mouse_enter_image(
                    gui_state
                )
        )

        image_label.bind(
            "<Leave>",
            lambda event:
                mouse_leave_image(
                    gui_state
                )
        )

        visual_gui_ready.set()

        process_visual_queue(
            gui_state
        )

        root.mainloop()

    except Exception as exc:

        print(
            "❌ Tkinter GUI error:",
            exc
        )

        visual_gui_ready.set()

    finally:

        try:

            if root is not None:
                root.destroy()

        except Exception:
            pass


# ============================================================
# PROCESS VISUAL QUEUE
# ============================================================

def process_visual_queue(gui_state):

    try:

        while True:

            command = visual_queue.get_nowait()

            if command["type"] == "show":

                display_visual(
                    gui_state,
                    command
                )

            elif command["type"] == "hide":

                hide_visual(
                    gui_state["root"]
                )

    except queue.Empty:

        pass

    root = gui_state["root"]

    if not visual_gui_stop.is_set():

        root.after(
            50,
            process_visual_queue,
            gui_state
        )


# ============================================================
# DISPLAY VISUAL
# ============================================================

def display_visual(
    gui_state,
    command
):

    root = gui_state["root"]

    image_bytes = command["image_bytes"]

    title = command["title"]

    explanation = command["explanation"]

    key_points = command["key_points"]

    examples = command.get(
        "examples",
        []
    )

    try:

        # ----------------------------------------------------
        # Load image
        # ----------------------------------------------------

        image = Image.open(
            io.BytesIO(image_bytes)
        ).convert("RGB")

        # ----------------------------------------------------
        # Screen dimensions
        # ----------------------------------------------------

        screen_w = root.winfo_screenwidth()

        screen_h = root.winfo_screenheight()

        # ----------------------------------------------------
        # Image size
        # ----------------------------------------------------

        max_image_w = int(
            screen_w * 0.55
        )

        max_image_h = int(
            screen_h * 0.35
        )

        image.thumbnail(
            (
                max_image_w,
                max_image_h
            ),
            Image.Resampling.LANCZOS
        )

        # ----------------------------------------------------
        # Convert image
        # ----------------------------------------------------

        photo = ImageTk.PhotoImage(
            image
        )

        gui_state["photo"] = photo

        gui_state[
            "image_label"
        ].configure(
            image=photo
        )

        # ----------------------------------------------------
        # Title
        # ----------------------------------------------------

        gui_state[
            "title_label"
        ].configure(
            text=title.upper()
        )

        # ----------------------------------------------------
        # Explanation
        # ----------------------------------------------------

        gui_state[
            "explanation_label"
        ].configure(
            text=explanation
        )

        # ----------------------------------------------------
        # Bullet points
        # ----------------------------------------------------

        if key_points:

            points_text = "\n".join(
                f"• {point}"
                for point in key_points[:4]
            )

        else:

            points_text = ""

        gui_state[
            "points_label"
        ].configure(
            text=points_text
        )

        # ----------------------------------------------------
        # Examples
        # ----------------------------------------------------

        if examples:

            examples_text = (
                "Examples:\n"
                + "\n".join(
                    f"• {example}"
                    for example in examples[:2]
                )
            )

        else:

            examples_text = ""

        gui_state[
            "examples_label"
        ].configure(
            text=examples_text
        )

        # ----------------------------------------------------
        # Show window
        # ----------------------------------------------------

        root.deiconify()

        root.attributes(
            "-fullscreen",
            True
        )

        root.attributes(
            "-topmost",
            True
        )

        root.lift()

        root.focus_force()

        gui_state["visible"] = True

        schedule_visual_close(
            gui_state
        )

        print(
            "🖼️ Visual popup displayed."
        )

    except Exception as exc:

        print(
            "❌ Could not display visual:",
            exc
        )


# ============================================================
# SCHEDULE VISUAL CLOSE
# ============================================================

def schedule_visual_close(gui_state):

    root = gui_state["root"]

    cancel_visual_timer(
        gui_state
    )

    gui_state["close_job"] = root.after(
        int(
            VISUAL_TIMEOUT * 1000
        ),
        lambda:
            hide_visual(root)
    )


# ============================================================
# CANCEL VISUAL TIMER
# ============================================================

def cancel_visual_timer(gui_state):

    job = gui_state.get(
        "close_job"
    )

    if job is not None:

        try:

            gui_state[
                "root"
            ].after_cancel(
                job
            )

        except Exception:

            pass

    gui_state[
        "close_job"
    ] = None


# ============================================================
# MOUSE ENTER
# ============================================================

def mouse_enter_image(gui_state):

    cancel_visual_timer(
        gui_state
    )

    gui_state[
        "instruction_label"
    ].configure(
        text=(
            "Image locked — "
            "move the mouse away when you are finished"
        )
    )

    print(
        "🖱️ Mouse over image — "
        "visual timer paused."
    )


# ============================================================
# MOUSE LEAVE
# ============================================================

def mouse_leave_image(gui_state):

    gui_state[
        "instruction_label"
    ].configure(
        text=(
            "Visual will close in "
            "5.5 seconds"
        )
    )

    schedule_visual_close(
        gui_state
    )

    print(
        "🖱️ Mouse left image — "
        "visual timer restarted."
    )


# ============================================================
# HIDE VISUAL
# ============================================================

def hide_visual(root):

    try:

        root.withdraw()

    except Exception:

        pass


# ============================================================
# REQUEST VISUAL
# ============================================================

def request_visual(
    image_bytes,
    title,
    explanation,
    key_points,
    examples
):

    visual_queue.put({

        "type":
            "show",

        "image_bytes":
            image_bytes,

        "title":
            title,

        "explanation":
            explanation,

        "key_points":
            key_points,

        "examples":
            examples
    })


# ============================================================
# CLOSE VISUAL
# ============================================================

def request_visual_close():

    visual_queue.put({
        "type": "hide"
    })


# ============================================================
# AI + IMAGE PIPELINE
# ============================================================

def process_text(text):

    if not assistant_active:

        return

    print(
        f"\n🎤 Heard: {text}"
    )

    result = ai_process(
        text
    )

    if not result:

        print(
            "Skipped — no visual subject."
        )

        update_ui_state(
            status="No visual subject detected."
        )

        return

    print(
        "🔍 Visual query:",
        result["query"]
    )

    update_ui_state(
        status="Searching for visual...",
        topic=result["title"],
        query=result["query"],
        explanation=result["explanation"],
        key_points=result["key_points"],
        examples=result["examples"]
    )

    urls = search_images(
        result["query"]
    )

    if not urls:

        print(
            "❌ No image URLs found."
        )

        update_ui_state(
            status="No image found."
        )

        return

    image_bytes = get_fast_image(
        urls
    )

    if not image_bytes:

        print(
            "❌ No usable image found."
        )

        update_ui_state(
            status="Could not download a valid image."
        )

        return

    print(
        "🖼️ Image downloaded."
    )

    request_visual(

        image_bytes,

        result["title"],

        result["explanation"],

        result["key_points"],

        result["examples"]
    )

    update_ui_state(
        status="Visual displayed."
    )


# ============================================================
# MICROPHONE DEVICE SELECTION
# ============================================================

def find_microphone(p):

    supported_rates = [
        16000,
        44100,
        48000
    ]

    def rate_supported(index):

        for rate in supported_rates:

            try:

                if p.is_format_supported(

                    rate,

                    input_device=index,

                    input_channels=CHANNELS,

                    input_format=pyaudio.paInt16

                ):

                    return rate

            except Exception:

                pass

        return None

    # --------------------------------------------------------
    # Forced microphone
    # --------------------------------------------------------

    forced = os.getenv(
        "MIC_DEVICE_INDEX"
    )

    if forced:

        try:

            forced_index = int(
                forced
            )

            forced_rate = rate_supported(
                forced_index
            )

            if forced_rate:

                return (
                    forced_index,
                    forced_rate
                )

        except ValueError:

            pass

    # --------------------------------------------------------
    # Default microphone
    # --------------------------------------------------------

    try:

        default_index = int(
            p.get_default_input_device_info()[
                "index"
            ]
        )

    except Exception:

        default_index = None

    if default_index is not None:

        rate = rate_supported(
            default_index
        )

        if rate:

            return (
                default_index,
                rate
            )

    # --------------------------------------------------------
    # Search microphones
    # --------------------------------------------------------

    for index in range(
        p.get_device_count()
    ):

        try:

            info = p.get_device_info_by_index(
                index
            )

            if info.get(
                "maxInputChannels",
                0
            ) <= 0:

                continue

            rate = rate_supported(
                index
            )

            if rate:

                return (
                    index,
                    rate
                )

        except Exception:

            continue

    return (
        None,
        None
    )


# ============================================================
# MICROPHONE CALIBRATION
# ============================================================

def calibrate_microphone(
    stream,
    rate
):

    print(
        "\n🔧 Calibrating microphone..."
    )

    print(
        "Please remain quiet for 2 seconds."
    )

    noise_levels = []

    total_chunks = int(
        rate
        / CHUNK
        * CALIBRATION_SECONDS
    )

    for _ in range(
        total_chunks
    ):

        if stop_event.is_set():
            return None

        try:

            data = stream.read(
                CHUNK,
                exception_on_overflow=False
            )

            rms = audioop.rms(
                data,
                2
            )

            noise_levels.append(
                rms
            )

        except Exception as exc:

            print(
                "Calibration read error:",
                exc
            )

    if not noise_levels:
        return None

    average = (
        sum(noise_levels)
        / len(noise_levels)
    )

    variance = (
        sum(
            (x - average) ** 2
            for x in noise_levels
        )
        / len(noise_levels)
    )

    std_dev = (
        variance ** 0.5
    )

    threshold = max(
        180,
        average + (
            2.5 * std_dev
        ),
        average * 1.5
    )

    threshold = min(
        threshold,
        1800
    )

    print(
        f"Noise average: {average:.1f}"
    )

    print(
        f"Noise variation: {std_dev:.1f}"
    )

    print(
        f"Speech threshold: {threshold:.1f}"
    )

    return threshold


# ============================================================
# VOICE LISTENER
# ============================================================

def voice_listener():

    global voice_thread

    p = pyaudio.PyAudio()

    stream = None

    try:

        device_index, rate = find_microphone(
            p
        )

        if (
            device_index is None
            or rate is None
        ):

            print(
                "❌ No supported microphone found."
            )

            return

        info = p.get_device_info_by_index(
            device_index
        )

        print(
            f"\n🎙️ Using microphone: "
            f"{info['name']}"
        )

        print(
            f"🎵 Sample rate: {rate}"
        )

        stream = p.open(

            format=pyaudio.paInt16,

            channels=CHANNELS,

            rate=rate,

            input=True,

            input_device_index=device_index,

            frames_per_buffer=CHUNK
        )

        threshold = calibrate_microphone(
            stream,
            rate
        )

        if threshold is None:
            return

        if stop_event.is_set():
            return

        print(
            "\n============================================================"
        )

        print(
            "🎤 HANDS-FREE VISUAL EXPLAINER IS LISTENING"
        )

        print(
            "Speak normally. Pause briefly between thoughts."
        )

        print(
            "============================================================"
        )

        silence_chunks = max(
            1,
            int(
                rate
                / CHUNK
                * SILENCE_SECONDS
            )
        )

        min_speech_chunks = max(
            1,
            int(
                rate
                / CHUNK
                * MIN_SPEECH_SECONDS
            )
        )

        max_speech_chunks = max(
            1,
            int(
                rate
                / CHUNK
                * MAX_SPEECH_SECONDS
            )
        )

        pre_speech_chunks = max(
            1,
            int(
                rate
                / CHUNK
                * PRE_SPEECH_SECONDS
            )
        )

        frames = []

        pre_buffer = []

        speaking = False

        silent_chunks = 0

        speech_chunks = 0

        while not stop_event.is_set():

            try:

                data = stream.read(
                    CHUNK,
                    exception_on_overflow=False
                )

            except Exception as exc:

                print(
                    "❌ Microphone read error:",
                    exc
                )

                break

            energy = audioop.rms(
                data,
                2
            )

            pre_buffer.append(
                data
            )

            if len(pre_buffer) > pre_speech_chunks:

                pre_buffer.pop(0)

            # ------------------------------------------------
            # Speech
            # ------------------------------------------------

            if energy >= threshold:

                if not speaking:

                    print(
                        "🟢 Speech detected"
                    )

                    frames = list(
                        pre_buffer
                    )

                    speech_chunks = len(
                        frames
                    )

                speaking = True

                silent_chunks = 0

                frames.append(
                    data
                )

                speech_chunks += 1

                if speech_chunks >= max_speech_chunks:

                    print(
                        "⏱️ Maximum speech segment reached."
                    )

                    finish_speech_segment(
                        frames,
                        rate,
                        min_speech_chunks
                    )

                    frames = []

                    pre_buffer = []

                    speaking = False

                    silent_chunks = 0

                    speech_chunks = 0

            # ------------------------------------------------
            # Silence
            # ------------------------------------------------

            elif speaking:

                silent_chunks += 1

                frames.append(
                    data
                )

                if silent_chunks >= silence_chunks:

                    finish_speech_segment(
                        frames,
                        rate,
                        min_speech_chunks
                    )

                    frames = []

                    pre_buffer = []

                    speaking = False

                    silent_chunks = 0

                    speech_chunks = 0

    except Exception as exc:

        print(
            "❌ Voice listener error:",
            exc
        )

    finally:

        if stream is not None:

            try:
                stream.stop_stream()
            except Exception:
                pass

            try:
                stream.close()
            except Exception:
                pass

        try:
            p.terminate()
        except Exception:
            pass

        print(
            "Voice listener stopped."
        )

        with state_lock:

            if (
                threading.current_thread()
                is voice_thread
            ):

                voice_thread = None


# ============================================================
# FINISH SPEECH SEGMENT
# ============================================================

def finish_speech_segment(
    frames,
    rate,
    minimum_chunks
):

    if len(frames) < minimum_chunks:

        print(
            "Speech segment too short — ignored."
        )

        return

    if stop_event.is_set():
        return

    print(
        "🛑 Speech ended — processing..."
    )

    audio_frames = frames.copy()

    threading.Thread(

        target=transcribe_and_process,

        args=(
            audio_frames,
            rate
        ),

        daemon=True

    ).start()


# ============================================================
# TRANSCRIPTION
# ============================================================

def transcribe_and_process(
    frames,
    rate
):

    if not transcription_lock.acquire(
        blocking=False
    ):

        print(
            "⏳ Previous speech is still being processed."
        )

        return

    wav_path = os.path.join(

        BASE_DIR,

        "visual_explainer_"
        f"{uuid.uuid4().hex}.wav"
    )

    try:

        with wave.open(
            wav_path,
            "wb"
        ) as wf:

            wf.setnchannels(
                CHANNELS
            )

            wf.setsampwidth(
                2
            )

            wf.setframerate(
                rate
            )

            wf.writeframes(
                b"".join(frames)
            )

        with sr.AudioFile(
            wav_path
        ) as source:

            audio = recognizer.record(
                source
            )

        if stop_event.is_set():
            return

        try:

            text = (
                recognizer
                .recognize_google(
                    audio,
                    language="en-IN"
                )
            )

        except sr.UnknownValueError:

            print(
                "⚠️ Could not understand the speech."
            )

            return

        except sr.RequestError as exc:

            print(
                "❌ Speech recognition service error:",
                exc
            )

            return

        text = text.strip()

        if not text:
            return

        print(
            f"🎤 Heard: {text}"
        )

        update_ui_state(
            heard=text,
            transcription=text,
            status=f'Heard: "{text}"'
        )

        process_text(
            text
        )

    except Exception as exc:

        print(
            "❌ Speech processing error:",
            exc
        )

    finally:

        try:
            os.remove(
                wav_path
            )
        except OSError:
            pass

        transcription_lock.release()


# ============================================================
# UI STATE UPDATE
# ============================================================

def update_ui_state(**updates):

    global ui_state

    with ui_clients_lock:

        ui_state.update(
            updates
        )

        message = json.dumps(
            ui_state
        )

        dead_clients = []

        for client_queue in ui_clients:

            try:

                client_queue.put_nowait(
                    message
                )

            except Exception:

                dead_clients.append(
                    client_queue
                )

        for client_queue in dead_clients:

            try:

                ui_clients.remove(
                    client_queue
                )

            except ValueError:

                pass


# ============================================================
# FLASK ROUTES
# ============================================================

@app.route("/")
def home():

    return send_from_directory(
        BASE_DIR,
        "visual_explainer.html"
    )


# ============================================================
# STATUS
# ============================================================

@app.route("/status")
def status():

    with state_lock:

        active = assistant_active

    return jsonify({
        "active": active
    })


# ============================================================
# EVENTS
# ============================================================

@app.route("/events")
def events():

    client_queue = queue.Queue()

    with ui_clients_lock:

        ui_clients.append(
            client_queue
        )

        initial_state = json.dumps(
            ui_state
        )

    def event_stream():

        try:

            yield (
                f"data: {initial_state}\n\n"
            )

            while True:

                try:

                    message = client_queue.get(
                        timeout=25
                    )

                    yield (
                        f"data: {message}\n\n"
                    )

                except queue.Empty:

                    yield ": heartbeat\n\n"

        except GeneratorExit:

            pass

        finally:

            with ui_clients_lock:

                try:

                    ui_clients.remove(
                        client_queue
                    )

                except ValueError:

                    pass

    return Response(

        event_stream(),

        mimetype="text/event-stream",

        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no"
        }
    )


# ============================================================
# TOGGLE
# ============================================================

@app.route(
    "/toggle",
    methods=["POST"]
)
def toggle():

    global assistant_active
    global voice_thread

    with state_lock:

        # ----------------------------------------------------
        # STOP
        # ----------------------------------------------------

        if assistant_active:

            assistant_active = False

            stop_event.set()

            request_visual_close()

            update_ui_state(
                active=False,
                status="Ready — microphone is inactive."
            )

            print(
                "Visual Explainer deactivated."
            )

            return jsonify({
                "active": False
            })

        # ----------------------------------------------------
        # START
        # ----------------------------------------------------

        assistant_active = True

        stop_event.clear()

        update_ui_state(
            active=True,
            status="Starting microphone..."
        )

        if (
            voice_thread is None
            or not voice_thread.is_alive()
        ):

            voice_thread = threading.Thread(

                target=voice_listener,

                name="Voice2Vision-Listener",

                daemon=True
            )

            voice_thread.start()

        print(
            "Visual Explainer activated."
        )

        return jsonify({
            "active": True
        })


# ============================================================
# START SERVER
# ============================================================

if __name__ == "__main__":

    print(
        "=" * 60
    )

    print(
        "VOICE2VISION — HANDS-FREE VISUAL EXPLAINER"
    )

    print(
        "=" * 60
    )

    print(
        "Starting visual display..."
    )

    start_visual_gui()

    print(
        "Visual display ready."
    )

    app.run(

        host="127.0.0.1",

        port=5001,

        debug=False,

        threaded=True
    )