let active = false;

async function toggleAssistant() {
  const res  = await fetch("/toggle", { method: "POST" });
  const data = await res.json();
  active = data.active;
  updateUI(active ? "activated" : "idle");
}

function updateUI(state) {
  const btn   = document.getElementById("toggle-btn");
  const dot   = document.getElementById("dot");
  const st    = document.getElementById("status-text");
  const orb   = document.getElementById("orb");
  const ring1 = document.getElementById("ring1");
  const ring2 = document.getElementById("ring2");
  const mic   = orb.querySelector("svg");

  if (state === "active") {
    btn.textContent = "Deactivate Assistant";
    btn.classList.add("active");
    dot.classList.add("on");
    st.textContent = "Listening... (say 'stop listening' to pause)";
    st.classList.add("on");
    orb.classList.add("active");
    ring1.classList.add("pulse");
    ring2.classList.add("pulse");
    mic.setAttribute("stroke", "#8888ee");

  } else {
    btn.textContent = "Activate Assistant";
    btn.classList.remove("active");
    dot.classList.remove("on");
    st.textContent = "Idle — click to activate";
    st.classList.remove("on");
    orb.classList.remove("active");
    ring1.classList.remove("pulse");
    ring2.classList.remove("pulse");
    mic.setAttribute("stroke", "#6666aa");
  }
}

async function toggleAssistant() {
  const res  = await fetch("/toggle", { method: "POST" });
  const data = await res.json();
  active = data.active;
  updateUI(active ? "active" : "idle");
}

// ── Live activity log via SSE ──────────────────────────────────
const logEl = document.getElementById("log");

const evtSource = new EventSource("/events");
evtSource.onmessage = (e) => {
  const item = JSON.parse(e.data);

  // Handle wake word state changes from backend
  if (item.type === "state") {
    if (item.state === "active") {
      updateUI("active");
    } else if (item.state === "idle") {
      updateUI("sleeping");
    }
    return;
  }

  // Normal pipeline log entry
  prependLog(item);
};

function prependLog({ heard, query, success, time }) {
  // Don't log wake word / stop command events
  if (query === "activated" || query === "deactivated") return;

  const div = document.createElement("div");
  div.className = "log-item";
  div.innerHTML = `
    <span class="log-time">${time}</span>
    <div>
      <div class="log-heard">Heard: "${heard}"</div>
      <div class="log-query">
        Query: ${query}
        <span class="log-badge ${success ? "ok" : ""}">
          ${success ? "image shown" : "no match"}
        </span>
      </div>
    </div>`;
  logEl.prepend(div);

  while (logEl.children.length > 10) logEl.removeChild(logEl.lastChild);
}

// ── Restore state on page refresh ─────────────────────────────
fetch("/status")
  .then(r => r.json())
  .then(d => {
    active = d.active;
    updateUI(active ? "activated" : "idle");
  });