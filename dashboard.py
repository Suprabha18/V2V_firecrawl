from flask import Flask, send_from_directory
import subprocess
import os
import sys
import webbrowser
import threading
import time

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FRONTEND_DIR = os.path.join(BASE_DIR, "frontend")

NORMAL_URL = "http://127.0.0.1:5000"
FULLSCREEN_URL = "http://127.0.0.1:5001"


# ============================================================
# DASHBOARD
# ============================================================

@app.route("/")
def dashboard():

    dashboard_file = os.path.join(
        BASE_DIR,
        "dashboard.html"
    )

    return send_from_directory(
        BASE_DIR,
        "dashboard.html"
    )


# ============================================================
# NORMAL MODE
# frontend/app.py
# Runs on port 5000
# ============================================================

@app.route("/normal")
def launch_normal():

    normal_file = os.path.join(
        FRONTEND_DIR,
        "app.py"
    )

    print("=" * 60)
    print("LAUNCHING NORMAL MODE")
    print("File:", normal_file)
    print("Exists:", os.path.exists(normal_file))
    print("=" * 60)

    if not os.path.exists(normal_file):
        return "ERROR: frontend/app.py not found!"

    subprocess.Popen(
        [sys.executable, normal_file],
        cwd=FRONTEND_DIR
    )

    def open_normal():
        time.sleep(2)
        webbrowser.open(NORMAL_URL)

    threading.Thread(
        target=open_normal,
        daemon=True
    ).start()

    # Immediately return to dashboard
    return """
    <script>
        window.location.href = "/";
    </script>
    """


# ============================================================
# FULL SCREEN MODE
# visual_explainer.py
# Runs on port 5001
# ============================================================

@app.route("/fullscreen")
def launch_fullscreen():

    fullscreen_file = os.path.join(
        BASE_DIR,
        "visual_explainer.py"
    )

    print("=" * 60)
    print("LAUNCHING FULL SCREEN MODE")
    print("File:", fullscreen_file)
    print("Exists:", os.path.exists(fullscreen_file))
    print("=" * 60)

    if not os.path.exists(fullscreen_file):
        return "ERROR: visual_explainer.py not found!"

    subprocess.Popen(
        [sys.executable, fullscreen_file],
        cwd=BASE_DIR
    )

    def open_fullscreen():
        time.sleep(3)
        webbrowser.open(FULLSCREEN_URL)

    threading.Thread(
        target=open_fullscreen,
        daemon=True
    ).start()

    # Immediately return to dashboard
    return """
    <script>
        window.location.href = "/";
    </script>
    """


# ============================================================
# START DASHBOARD
# ============================================================

if __name__ == "__main__":

    print("=" * 60)
    print("VOICE2VISION MODE DASHBOARD")
    print("=" * 60)

    print("Dashboard    :", "http://127.0.0.1:5050")
    print("Normal Mode  :", "http://127.0.0.1:5000")
    print("Full Screen  :", "http://127.0.0.1:5001")

    print("=" * 60)

    # Automatically open dashboard in browser
    def open_dashboard():
        time.sleep(1.5)
        webbrowser.open("http://127.0.0.1:5050")

    threading.Thread(
        target=open_dashboard,
        daemon=True
    ).start()

    app.run(
        host="127.0.0.1",
        port=5050,
        debug=False
    )