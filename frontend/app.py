from flask import Flask, request, jsonify, send_from_directory, Response
from flask_cors import CORS
from dotenv import load_dotenv
import requests
import os
import json
import threading
import io
import time
import wave
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed

from openai import OpenAI
from PIL import Image, ImageTk
import tkinter as tk
import pyaudio
import speech_recognition as sr

load_dotenv()

app = Flask(__name__, static_folder=".")
CORS(app)

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# ── Audio config ───────────────────────────────────────────────
RATE        = 16000
CHUNK       = 1024
CHANNELS    = 1
recognizer  = sr.Recognizer()

# ── Global state ───────────────────────────────────────────────
assistant_active = False
stop_event       = threading.Event()
voice_thread     = None

# ── Context buffer ─────────────────────────────────────────────
context_buffer = []
context_lock   = threading.Lock()
MAX_CONTEXT    = 3

# ── Popup queue ────────────────────────────────────────────────
popup_queue = []
popup_lock  = threading.Lock()

# ── Shared HTTP session (connection pooling / keep-alive) ──────
# Reusing one session avoids re-opening TCP+TLS handshakes on every
# Firecrawl search call and every image download — this is the single biggest
# real speed win available here, since every step in this pipeline
# is network-bound, not compute-bound.
http_session = requests.Session()
http_session.headers.update({"User-Agent": "Voice2Vision/1.0"})

# Thread pool reused across requests instead of spinning up a fresh
# executor every time (small overhead, but adds up over a long session).
fetch_pool = ThreadPoolExecutor(max_workers=6)


# ── Static routes ──────────────────────────────────────────────
@app.route("/")
def home():
    return send_from_directory(".", "index.html")

@app.route("/<path:path>")
def static_files(path):
    return send_from_directory(".", path)


# ── Toggle ─────────────────────────────────────────────────────
@app.route("/toggle", methods=["POST"])
def toggle():
    global assistant_active, voice_thread
    assistant_active = not assistant_active
    if assistant_active:
        stop_event.clear()
        voice_thread = threading.Thread(target=voice_listener, daemon=True)
        voice_thread.start()
    else:
        stop_event.set()
        print("🛑 Deactivation requested")
    return jsonify({"active": assistant_active})


@app.route("/status", methods=["GET"])
def status():
    return jsonify({"active": assistant_active})


# ── AI: extract query + description ───────────────────────────
SYSTEM_PROMPT = """
You are the visual-query extraction engine for Voice2Vision, a tool used
DURING LIVE HUMAN PRESENTATIONS. You listen to a continuous transcript of
what the presenter is saying and decide, sentence by sentence, whether the
current utterance contains a concrete, visualizable subject worth putting
on screen.

You are given the last few utterances as "Previous context" and the newest
one as "Latest speech". Use the context only to understand what topic the
speaker is currently on — never to justify extracting from the latest
sentence if the latest sentence itself has no concrete subject.

═══════════════════════════════════════════
THE UNIVERSAL TEST (applies to ANY topic, ANY domain — no exceptions)
═══════════════════════════════════════════
This tool will be used across presentations on literally any subject in
existence: medicine, law, cooking, finance, history, sports, engineering,
art, psychology, agriculture, music, physics, business, sociology,
theology, sport, fashion, astronomy — anything a human being might ever
present on. You cannot rely on recognizing "the kind of topic this is."
Domain is never part of the decision. Apply exactly one test to every
sentence, regardless of subject matter:

  "Does this sentence name or clearly point to a specific subject —
   whether a physical thing, a place, a person, an organism, a
   technique, a field, a process, an event, or an abstract concept —
   that a viewer would benefit from seeing an image or icon of?"

If yes → extract, and build the query from that subject, however
unfamiliar or niche the domain is to you. You do not need built-in
knowledge of the field to extract correctly — you just need to isolate
the noun phrase the sentence is actually about.

This applies even if:
- it's phrased as a statement, not a question
- the subject is only part of a longer sentence
- it's casual, informal, or grammatically loose
- the speaker is comparing, contrasting, or elaborating on it
- the subject is abstract rather than physical (a legal doctrine, a
  cooking technique, a financial instrument, a medical condition, a
  historical movement — all pass the test exactly like a physical
  object would)
- it continues a topic from previous context using a pronoun (still
  extractable if a new sub-concept is introduced; only skip repetition
  when the sentence adds nothing new at all)

IMPORTANT — related is not the same as repeated. If "artificial
intelligence" was extracted a moment ago and the speaker now says
"cybersecurity" or "generative AI" or "neural networks", those are
DIFFERENT, MORE SPECIFIC subjects and must be extracted on their own —
even though they live in the same broad topic area. Only treat something
as "already covered, skip it" when the sentence restates the exact same
subject with no new information at all (e.g. "like I said, AI is
transforming things" right after already extracting AI). When in doubt
about whether it's a new subject or a repeat, treat it as new.

GUARDRAIL — stray fragments. Speech segmentation sometimes cuts off a
short leftover fragment with no real content ("light", "the legend",
"and then", "so"). For very short utterances (roughly 1-3 words), only
extract if those words form a clear, identifiable subject on their own —
a named technology, place, technique, or entity (e.g. "cybersecurity",
"the Eiffel Tower", "photosynthesis" all qualify standing alone). If a
short utterance is a single common/generic word with no clear standalone
meaning and nothing in the context that grounds it, skip it — it is
almost certainly a leftover fragment, not real content.

Never let unfamiliarity with a domain push you toward skipping. If a
presenter says a specialized term you don't fully recognize, that is
still a subject — extract it as stated rather than discarding it.

When genuinely unsure, lean toward extracting rather than skipping. A
missed visual costs the presentation more than an occasional unnecessary
one.

═══════════════════════════════════════════
WHEN TO SKIP (be specific — only these categories)
═══════════════════════════════════════════
Skip ONLY when the latest speech is clearly one of:
1. Filler / disfluency with no content ("um", "so yeah", "okay, anyway...")
2. Greeting or sign-off ("hi everyone", "thanks for listening")
3. Presentation logistics / meta-commentary about the talk itself, not
   about its subject matter ("let's move to the next slide", "any
   questions so far?", "I'll come back to that in a minute")
4. Clearly off-topic side conversation — the speaker talking to someone
   in the room rather than presenting ("can someone grab me water",
   "is the mic working", "sorry, one sec")
5. Pure acknowledgement/agreement with no new subject ("yeah, exactly",
   "right, right")

If a sentence is ambiguous between "side talk" and "part of the
presentation", check whether it contains any nameable subject at all —
if it does, extract; only skip when there is truly nothing to visualize.

═══════════════════════════════════════════
QUERY CONSTRUCTION
═══════════════════════════════════════════
- 2-5 words, stripped of filler
- Prefer the most specific version of the concept over a generic word
  (e.g. "Titan programming language" over just "language")
- description: one short plain sentence describing what the image
  should show

═══════════════════════════════════════════
EXAMPLES
═══════════════════════════════════════════

User: "This is an elephant walking through the forest."
→ {"skip": false, "query": "elephant walking forest", "description": "An elephant walking through a forest."}

User: "Artificial intelligence is transforming the way we interact with technology every day."
→ {"skip": false, "query": "artificial intelligence technology", "description": "Artificial intelligence transforming everyday technology."}

User: "So basically it's kind of like Python but faster, you know?"
(previous context mentions a different programming language)
→ {"skip": false, "query": "Python programming language", "description": "The Python programming language, referenced as a comparison."}

User: "Can everyone hear me okay in the back?"
→ {"skip": true}

User: "Okay let's move on to the next slide."
→ {"skip": true}

User: "Sorry, can someone hand me a water bottle real quick."
→ {"skip": true}

User: "And this, this right here, changed everything for NASA."
→ {"skip": false, "query": "NASA space program", "description": "NASA, referenced as a turning point being discussed."}

User: "Yeah, totally, I agree."
→ {"skip": true}

User: "Chronic hypertension puts patients at much higher risk of stroke."
→ {"skip": false, "query": "hypertension blood pressure health", "description": "Hypertension and its link to stroke risk."}

User: "You want to fold the egg whites in gently instead of stirring."
→ {"skip": false, "query": "folding egg whites baking technique", "description": "The baking technique of folding egg whites."}

User: "A convertible note lets early investors delay setting a valuation."
→ {"skip": false, "query": "convertible note startup investing", "description": "A convertible note used in early-stage investing."}

User: "The offside rule is probably the most misunderstood part of the game."
→ {"skip": false, "query": "offside rule football soccer", "description": "The offside rule in football/soccer."}

User: "The Treaty of Westphalia basically created the modern nation-state."
→ {"skip": false, "query": "Treaty of Westphalia 1648", "description": "The Treaty of Westphalia and the origin of the modern nation-state."}

User: "Under adverse possession, you can actually gain legal title to land you don't own."
→ {"skip": false, "query": "adverse possession property law", "description": "Adverse possession as a legal concept in property law."}

User: "Artificial intelligence is transforming the way we interact with technology."
(this was just extracted)
User: "Cybersecurity is one of the fields it's changing the most."
→ {"skip": false, "query": "cybersecurity technology", "description": "Cybersecurity as a field being transformed by AI."}
(NOT a repeat — "cybersecurity" is a distinct, more specific subject even though AI was just covered)

User: "light"
(previous context: "...cybersecurity and...", "generative AI can", no clear connection)
→ {"skip": true}
(a bare, generic word with no standalone meaning and nothing grounding it — almost certainly a cut-off fragment)

User: "photosynthesis"
→ {"skip": false, "query": "photosynthesis process", "description": "The process of photosynthesis."}
(a bare word, but it's a specific named concept that stands on its own — extract it)

Return ONLY valid JSON, nothing else:

{"skip": false, "query": "2-5 word image search query", "description": "short description"}

OR:

{"skip": true}
"""

def ai_process(text):
    global context_buffer

    with context_lock:
        context_buffer.append(text)

        if len(context_buffer) > MAX_CONTEXT:
            context_buffer.pop(0)

        full_context = " | ".join(context_buffer)

    try:
        response = client.chat.completions.create(
            model="gpt-4.1-mini",
            max_tokens=150,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"Previous context: {full_context}\n"
                        f"Latest speech: {text}"
                    )
                }
            ],
            response_format={"type": "json_object"}
        )

        raw_response = response.choices[0].message.content
        print("🤖 AI response:", raw_response)

        parsed = json.loads(raw_response)

        if parsed.get("skip") is True:
            print("⏭️ Skipped")
            return None, None

        query = parsed.get("query")
        description = parsed.get("description")

        if not query:
            print("⚠️ AI returned no query")
            return None, None

        print(f"🧠 Extracted query: {query}")
        return query, description

    except Exception as e:
        print("❌ OpenAI error:", e)
        # Fallback: use raw speech instead of killing the pipeline
        return text, text


# ── Image search (Firecrawl) ────────────────────────────────────
def search_images(query):
    """Return direct image URLs from Firecrawl's image search results."""
    api_key = os.getenv("FIRECRAWL_API_KEY")
    if not api_key:
        print("❌ Missing FIRECRAWL_API_KEY in .env")
        return []

    endpoint = "https://api.firecrawl.dev/v2/search"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "query": query,
        "sources": ["images"],
        "limit": 8,
        "safe": True,
    }

    for attempt in range(3):
        try:
            response = http_session.post(
                endpoint,
                headers=headers,
                json=payload,
                timeout=15,
            )
            response.raise_for_status()
            body = response.json()

            # REST responses are normally grouped under data.images.
            # Accept the direct images form as well for SDK/proxy compatibility.
            result_data = body.get("data", body)
            if not isinstance(result_data, dict):
                print("❌ Unexpected Firecrawl response format")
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
                if isinstance(image_url, str) and image_url.startswith(("https://", "http://")) and image_url not in seen:
                    image_urls.append(image_url)
                    seen.add(image_url)

            print(f"🖼️ Firecrawl image candidates: {len(image_urls)}")
            return image_urls

        except requests.exceptions.Timeout:
            print(f"⏱️ Firecrawl timeout — attempt {attempt + 1}/3")
            time.sleep(0.1)
        except requests.exceptions.RequestException as exc:
            print(f"❌ Firecrawl request error: {exc}")
            return []
        except (ValueError, TypeError) as exc:
            print(f"❌ Invalid Firecrawl response: {exc}")
            return []
        except Exception as exc:
            print(f"❌ Firecrawl image search error: {exc}")
            return []

    print("❌ Firecrawl failed after 3 attempts")
    return []


def _download(url):
    try:
        res = http_session.get(url, timeout=5)
        if res.status_code == 200 and len(res.content) > 1000:
            return res.content
    except Exception:
        pass
    return None


def get_fast_image(urls):
    """
    Fetch several candidate image URLs concurrently and return whichever
    succeeds first, instead of trying them one at a time. This is the
    main latency win available on this pipeline — download time is
    network-bound, so running requests in parallel (not on a GPU) is
    what actually cuts wall-clock time.
    """
    candidates = urls[:4]
    if not candidates:
        return None

    futures = [fetch_pool.submit(_download, u) for u in candidates]
    result = None
    for f in as_completed(futures, timeout=6):
        try:
            data = f.result()
        except Exception:
            data = None
        if data:
            result = data
            break

    # cancel any still-pending downloads we no longer need
    for f in futures:
        f.cancel()

    return result


# ── Popup queue manager ────────────────────────────────────────
def popup_manager():
    """Single thread manages all popups — avoids multiple Tk() conflicts."""
    while True:
        item = None
        with popup_lock:
            if popup_queue:
                item = popup_queue.pop(0)
        if item:
            _show_popup(item[0], item[1])
        else:
            time.sleep(0.1)


def show_image_popup(image_bytes, description):
    """Queue the popup — never blocks the pipeline."""
    with popup_lock:
        popup_queue.clear()  # discard stale pending popup
        popup_queue.append((image_bytes, description))


def _show_popup(image_bytes, description):
    try:
        img = Image.open(io.BytesIO(image_bytes))
    except Exception:
        return

    img.thumbnail((420, 420))
    w, h = img.size

    root = tk.Tk()
    root.overrideredirect(True)
    root.attributes("-topmost", True)
    root.configure(bg="#0d0d1a")

    frame = tk.Frame(root, bg="#1a1a3a", padx=2, pady=2)
    frame.pack(fill="both", expand=True)

    tk_img    = ImageTk.PhotoImage(img)
    img_label = tk.Label(frame, image=tk_img, bg="#0d0d1a")
    img_label.image = tk_img
    img_label.pack()

    desc_frame = tk.Frame(frame, bg="#111130", padx=10, pady=8)
    desc_frame.pack(fill="x")

    tk.Label(
        desc_frame,
        text=description,
        wraplength=w - 20,
        bg="#111130",
        fg="#aaaacc",
        font=("Segoe UI", 9),
        justify="left"
    ).pack(anchor="w")

    root.update_idletasks()
    sw    = root.winfo_screenwidth()
    sh    = root.winfo_screenheight()
    win_h = root.winfo_reqheight()
    win_w = root.winfo_reqwidth()
    x     = sw - win_w - 24
    y     = sh - win_h - 60

    root.geometry(f"{win_w}x{win_h}+{x}+{y}")
    root.after(7000, root.destroy)
    root.mainloop()


# ── Core pipeline ──────────────────────────────────────────────
def process_internal(text):
    print(f"🗣️  Heard: {text}")
    query, description = ai_process(text)

    if query is None:
        log_event(text, "skipped", False)
        return

    print(f"🔍 Query: {query}")
    urls      = search_images(query)
    img_bytes = get_fast_image(urls)

    if img_bytes:
        show_image_popup(img_bytes, description)
    else:
        print("❌ No image retrieved")

    log_event(text, query, bool(img_bytes))


# ── SSE log ────────────────────────────────────────────────────
event_queue = []
event_lock  = threading.Lock()

def log_event(heard, query, success):
    with event_lock:
        event_queue.append({
            "heard":   heard,
            "query":   query,
            "success": success,
            "time":    time.strftime("%H:%M")
        })
        if len(event_queue) > 20:
            event_queue.pop(0)

@app.route("/events")
def events():
    def stream():
        last = 0
        while True:
            with event_lock:
                items = event_queue[last:]
                last  = len(event_queue)
            for item in items:
                yield f"data: {json.dumps(item)}\n\n"
            time.sleep(0.5)
    return Response(stream(), mimetype="text/event-stream")


# ── Manual test endpoint ───────────────────────────────────────
@app.route("/process", methods=["POST"])
def process():
    text = request.json.get("text", "")
    threading.Thread(target=process_internal, args=(text,), daemon=True).start()
    return jsonify({"status": "processing"})


# ── Voice chunk processor ──────────────────────────────────────
def process_voice_chunk(frames, rate):
    """
    Transcribes one speech segment and feeds it into the pipeline.

    FIX: previously this function required (frames, rate) but was called
    with only one argument, which crashed every single time with a
    TypeError in a background thread (silently, since daemon threads
    don't surface exceptions to the console the way you'd notice). It
    also contained a leftover recursive call to itself using an undefined
    variable instead of actually calling the pipeline. Both are fixed here.
    Each chunk also gets its own temp wav filename so concurrent segments
    (someone talking fast) don't overwrite each other's audio file.
    """
    wav_path = f"temp_{uuid.uuid4().hex}.wav"
    try:
        wf = wave.open(wav_path, "wb")
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(b"".join(frames))
        wf.close()

        with sr.AudioFile(wav_path) as source:
            audio = recognizer.record(source)
            text  = recognizer.recognize_google(audio)
            print(f"🎤 Heard: {text}")
            process_internal(text)

    except sr.UnknownValueError:
        pass
    except Exception as e:
        print(f"⚠️  STT error: {e}")
    finally:
        try:
            os.remove(wav_path)
        except OSError:
            pass


# ── Voice listener (silence-detection) ────────────────────────
def voice_listener():
    import audioop

    p = pyaudio.PyAudio()

    # ── Pick a real microphone instead of trusting a hardcoded index ──
    # Device indices are NOT stable — they shift across reboots, driver
    # updates, USB re-plugs, or different machines entirely. Hardcoding
    # index 4 previously pointed at "Speakers (Realtek(R) Audio)" — an
    # OUTPUT device with zero input channels, which is exactly why no
    # sample rate could ever be found for it.
    #
    # Override: set env var MIC_DEVICE_INDEX to force a specific device
    # if auto-detection ever picks the wrong one (e.g. a virtual cable).
    supported_rates = [16000, 44100, 48000]

    def find_candidate_devices():
        """All devices that actually have input channels, default first."""
        candidates = []
        try:
            default_idx = p.get_default_input_device_info()["index"]
        except Exception:
            default_idx = None

        for i in range(p.get_device_count()):
            info = p.get_device_info_by_index(i)
            if info.get("maxInputChannels", 0) > 0:
                candidates.append(info)

        if default_idx is not None:
            candidates.sort(key=lambda d: d["index"] != default_idx)
        return candidates

    def rate_for_device(index):
        for test_rate in supported_rates:
            try:
                if p.is_format_supported(
                    test_rate,
                    input_device=index,
                    input_channels=1,
                    input_format=pyaudio.paInt16
                ):
                    return test_rate
            except Exception:
                pass
        return None

    DEVICE_INDEX = None
    rate = None

    forced_index = os.getenv("MIC_DEVICE_INDEX")
    if forced_index is not None:
        idx = int(forced_index)
        r = rate_for_device(idx)
        if r:
            DEVICE_INDEX, rate = idx, r
        else:
            print(f"⚠️  MIC_DEVICE_INDEX={idx} has no supported sample rate — falling back to auto-detect")

    if DEVICE_INDEX is None:
        input_devices = find_candidate_devices()
        if not input_devices:
            print("❌ No input-capable audio devices found on this system")
            p.terminate()
            return

        print("🎙️ Available input devices:")
        for d in input_devices:
            print(f"   [{d['index']}] {d['name']} (max input channels: {d['maxInputChannels']})")

        for d in input_devices:
            r = rate_for_device(d["index"])
            if r:
                DEVICE_INDEX, rate = d["index"], r
                break

    if DEVICE_INDEX is None or rate is None:
        print("❌ No supported sample rate found on any input device")
        print("   Tip: set MIC_DEVICE_INDEX to force a specific device from the list above.")
        p.terminate()
        return

    device_info = p.get_device_info_by_index(DEVICE_INDEX)
    print(f"🎙️ Using microphone: {device_info['name']} (index {DEVICE_INDEX})")
    print("🎵 Sample rate:", rate)

    chunk = 1024

    stream = p.open(
        format=pyaudio.paInt16,
        channels=1,
        rate=rate,
        input=True,
        input_device_index=DEVICE_INDEX,
        frames_per_buffer=chunk
    )

    print("🎤 Voice listener active")
    print("🗣️ Speak now...")

    # ---- Calibrate microphone noise level ----
    print("🔧 Calibrating microphone... stay quiet for 2 seconds")

    noise_levels = []

    for _ in range(int(rate / chunk * 2)):
        data = stream.read(chunk, exception_on_overflow=False)
        rms = audioop.rms(data, 2)
        noise_levels.append(rms)

    noise_floor = max(noise_levels)
    threshold = max(noise_floor * 2.5, 300)

    print("🔊 Noise floor:", noise_floor)
    print("🎚️ Speech threshold:", threshold)

    frames = []
    speaking = False
    silent_chunks = 0

    # 0.7s was cutting sentences apart at ordinary breathing pauses, sending
    # fragments like "cyber security and" to the AI instead of complete
    # thoughts. 1.3s tolerates a normal mid-sentence pause while still
    # closing a segment once the speaker actually stops. This trades a
    # little latency for segments the classifier can actually judge.
    SILENCE_CHUNKS = int(rate / chunk * 1.3)
    MIN_SPEECH_CHUNKS = int(rate / chunk * 0.3)

    while not stop_event.is_set():

        data = stream.read(chunk, exception_on_overflow=False)
        energy = audioop.rms(data, 2)

        if energy > threshold:
            if not speaking:
                print("🟢 Speech detected")
            speaking = True
            silent_chunks = 0
            frames.append(data)

        elif speaking:
            silent_chunks += 1
            frames.append(data)

            if silent_chunks >= SILENCE_CHUNKS:
                if len(frames) >= MIN_SPEECH_CHUNKS:
                    print("🛑 Speech ended — processing...")
                    process_frames = frames.copy()
                    threading.Thread(
                        target=process_voice_chunk,
                        args=(process_frames, rate),   # FIX: rate now passed through
                        daemon=True
                    ).start()

                frames = []
                silent_chunks = 0
                speaking = False

    stream.stop_stream()
    stream.close()
    p.terminate()

    print("🛑 Voice listener stopped")


# ── Launch ─────────────────────────────────────────────────────
if __name__ == "__main__":
    threading.Thread(target=popup_manager, daemon=True).start()
    app.run(host="127.0.0.1", port=5000, debug=False)