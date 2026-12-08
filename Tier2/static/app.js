// js design dashboard

const $ = (id) => document.getElementById(id);
const POLL_MS = 5000;
const SNOOZE_MS = 5 * 60 * 1000; // 5 minutes
const SESSION_KEY = "hydrostudy.sessionStart";

let lastSummary = null;
let snoozeUntil = 0;

//API
async function call(path, method = "GET") {
  const res = await fetch(path, { method });
  if (!res.ok) throw new Error(`${res.status} ${res.statusText}`);
  return res.json();
}

// refresh summary and events
async function refresh() {
  try {
    const [summary, events] = await Promise.all([call("/api/summary"), call("/api/events?limit=10")]);
    lastSummary = summary;
    renderSummary(summary);
    renderEvents(events);
    updateReminder();
    setConn(true);
  } catch (err) {
    setConn(false);
    console.error(err);
  }
}

// setup connection
function setConn(ok) {
  $("conn").className = "conn " + (ok ? "ok" : "bad");
  $("connText").textContent = ok ? "Live" : "Offline - retrying";
}

// render summary
function renderSummary(s) {
  // sips progress
  $("pct").textContent = s.percent + "%";
  $("goalText").textContent = `${s.today_sips} / ${s.goal_sips} sips`;
  $("ringBar").style.strokeDashoffset = 326.7 * (1 - s.percent / 100);

  // training progress
  const { samples, needed } = s.training;
  $("trainBar").style.width = Math.min(100, Math.round((samples / needed) * 100)) + "%";
  $("trainText").textContent =
    samples >= needed ? `${needed} / ${needed} sips - ready to train` : `${samples} / ${needed} sips needed to train`;
  if (samples >= needed) $("trainMsg").classList.add("hidden"); // clear old "not enough data" message
}

// event labels for the events list
const EVENT_LABELS = {
  drinking: "Sip",
  container_appeared: "Bottle came into view",
  container_removed: "Bottle left view",
};

// render events list
function renderEvents(list) {
  const ul = $("events");
  ul.replaceChildren();
  if (!list.length) {
    const li = document.createElement("li");
    li.className = "muted";
    li.textContent = "No events yet.";
    ul.appendChild(li);
    return;
  }
  for (const e of list) {
    const li = document.createElement("li");
    const when = new Date(e.timestamp).toLocaleString([], { month: "short", day: "numeric", hour: "numeric", minute: "2-digit", second: "2-digit" });
    const left = document.createElement("span");
    const label = EVENT_LABELS[e.event_type] || e.event_type;
    left.textContent = `${when} - ${label}${e.duration_s != null ? ` (${e.duration_s}s)` : ""}`;
    const right = document.createElement("span");
    right.className = "tag";
    right.textContent = [e.container, e.confidence != null ? Math.round(e.confidence * 100) + "%" : null].filter(Boolean).join(" · ") || "—";
    li.append(left, right);
    ul.appendChild(li);
  }
}

// format minutes
function fmtMinutes(m) {
  const r = Math.round(m);
  if (r < 1) return "under 1 min";
  if (r < 60) return r + " min";
  return Math.floor(r / 60) + "h " + (r % 60) + "m";
}

// study session card
function sessionStart() {
  const v = localStorage.getItem(SESSION_KEY);
  return v ? Number(v) : null;
}

// render session card
function renderSession() {
  const start = sessionStart();
  const card = $("sessionCard");
  const btn = $("sessionBtn");
  if (start) {
    const sec = Math.floor((Date.now() - start) / 1000);
    const h = String(Math.floor(sec / 3600)).padStart(2, "0");
    const m = String(Math.floor((sec % 3600) / 60)).padStart(2, "0");
    const s = String(sec % 60).padStart(2, "0");
    $("timer").textContent = `${h}:${m}:${s}`;
    $("sessionHint").textContent = "Camera tracking is on. Keep your bottle in view while you study.";
    card.classList.add("active");
    btn.textContent = "End session";
    btn.classList.add("stop");
  } else {
    $("timer").textContent = "00:00:00";
    $("sessionHint").textContent = "Start a session and the camera on your laptop will watch for sips.";
    card.classList.remove("active");
    btn.textContent = "Start studying";
    btn.classList.remove("stop");
  }
  updateReminder();
}

// start/stop session
$("sessionBtn").addEventListener("click", () => {
  if (sessionStart()) {
    localStorage.removeItem(SESSION_KEY);
  } else {
    localStorage.setItem(SESSION_KEY, String(Date.now()));
    // lets the reminder reach you even if this tab is in the background while you study
    if ("Notification" in window && Notification.permission === "default") Notification.requestPermission();
  }
  renderSession();
});

// reminder pop up
const dialog = $("reminderDialog");

// reminder only pops up during study session
function dueNow() {
  return !!(sessionStart() && lastSummary && lastSummary.reminder.remind);
}


function updateReminder() {
  if (!dueNow()) {
    if (dialog.open) dialog.close(); //pop up goes away when drinking or session ends
    snoozeUntil = 0;
    return;
  }
  $("dialogText").textContent = lastSummary.reminder.message;
  if (!dialog.open && Date.now() >= snoozeUntil) {
    dialog.showModal();
    if ("Notification" in window && Notification.permission === "granted") {
      new Notification("Time to drink water", { body: lastSummary.reminder.message });
    }
  }
}


// reminder when user closes pop up box
dialog.addEventListener("close", () => {
  if (dueNow()) snoozeUntil = Date.now() + SNOOZE_MS;
});


// retrain model button
$("trainBtn").addEventListener("click", busy($("trainBtn"), async () => {
  const res = await call("/api/retrain", "POST");
  const showStats = res.trained;
  $("trainResult").classList.toggle("hidden", !showStats);
  $("trainMsg").classList.toggle("hidden", showStats);
  if (res.trained) {
    $("resUntil").textContent = res.minutes_until_next_sip <= 0 ? "Due now" : fmtMinutes(res.minutes_until_next_sip);
    $("resAvg").textContent = fmtMinutes(res.average_gap_min);
  } else {
    $("trainMsg").textContent = `Not enough data yet: ${res.reason}.`;
  }
  await refresh();
}));


// testing tools
function busy(btn, fn) {
  return async () => {
    btn.disabled = true;
    try { await fn(); } catch (e) { alert("Request failed: " + e.message); }
    btn.disabled = false;
  };
}


$("simBtn").addEventListener("click", busy($("simBtn"), async () => {
  await call("/api/demo/sip", "POST"); await refresh();
}));
$("autoBtn").addEventListener("click", busy($("autoBtn"), async () => {
  for (let i = 0; i < 5; i++) {
    await call("/api/demo/sip", "POST");
    await refresh();
    await new Promise((r) => setTimeout(r, 2000));
  }
}));

// simulate reminder pop up button
$("remindBtn").addEventListener("click", () => {
  if (dialog.open) return;
  const msg = "It's been 60 min since your last sip. You usually drink about every 45 min.";
  simulated = true;
  
  $("dialogText").textContent = msg;
  dialog.showModal();
  if ("Notification" in window) {
    if (Notification.permission === "granted") new Notification("Time to drink water", { body: msg });
    else if (Notification.permission === "default") Notification.requestPermission();
  }
});

$("seedBtn").addEventListener("click", busy($("seedBtn"), async () => {
  await call("/api/demo/seed", "POST"); await refresh();
}));
$("resetBtn").addEventListener("click", busy($("resetBtn"), async () => {
  await call("/api/demo/reset", "POST"); await refresh();
}));

// start session and refresh loop
renderSession();
refresh();
setInterval(refresh, POLL_MS);
setInterval(renderSession, 1000);