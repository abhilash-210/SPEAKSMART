import React, { useEffect, useRef, useState } from "react";

const API = "http://localhost:8000";

const BARS_DIMS = [
  "Topic",
  "Content",
  "Clarity",
  "Voice & Talk",
  "Eye Contact",
  "Nonverbal Expressiveness",
  "Overall Rating",
];

const SKILL_DIMS = BARS_DIMS.filter((d) => d !== "Overall Rating");

const GROUP_LABELS = {
  full_speaksmart: "Full Coaching",
  generic_control: "General Guide",
  waitlist: "Waitlist",
};

const SIGNAL_LABELS = {
  Facial: "Facial",
  Gaze: "Eye Contact",
  Acoustic: "Voice",
  Semantic: "Spoken Content",
};

const QUICK_TIPS = {
  Topic: {
    strong: "Strong topic framing. Keep anchoring your opening hook to why this topic matters to your audience.",
    good: "Good topic focus. Add a 10-second roadmap upfront so listeners immediately see where you are headed.",
    focus: "Open with a clear central question or takeaway, and tie each section back to your core theme.",
  },
  Content: {
    strong: "Well-supported content. Continue pairing claims with concrete examples or metrics.",
    good: "Solid substance. Strengthen your middle section with one specific real-world example or data point.",
    focus: "Trim tangential details and back every main point with one clear example or piece of evidence.",
  },
  Clarity: {
    strong: "Crisp and easy to follow. Your pacing and transitions keep listeners oriented.",
    good: "Generally clear. Use explicit signposts like 'First...', 'Next...', and 'In summary...' between points.",
    focus: "Break long sentences into shorter statements and pause for 1 second after key transitions.",
  },
  "Voice & Talk": {
    strong: "Confident vocal projection and tone. Keep using deliberate pauses to emphasize key ideas.",
    good: "Steady vocal delivery. Vary your pitch and stress 1–2 keywords per sentence to add energy.",
    focus: "Project slightly louder, slow down by 10% on key terms, and avoid rushing through sentence endings.",
  },
  "Eye Contact": {
    strong: "Strong, steady camera eye contact that builds trust and audience connection.",
    good: "Good eye contact overall. Keep brief bullet notes right below the webcam lens so your gaze stays lifted.",
    focus: "Anchor your gaze on the webcam lens during key points and avoid looking down at a script for long stretches.",
  },
  "Nonverbal Expressiveness": {
    strong: "Engaging facial warmth and natural movement that reinforce your spoken message.",
    good: "Natural presence. Add subtle eyebrow lift and head nods when introducing important insights.",
    focus: "Relax your shoulders, frame your upper torso clearly, and bring more facial warmth to your opening.",
  },
  "Overall Rating": {
    strong: "Polished, audience-ready presentation across content, voice, and camera presence.",
    good: "Solid presentation foundation. Focus on your lowest-scoring skill card to lift your overall impact.",
    focus: "Rehearse a 60-second segment targeting your priority focus area and re-record to track improvement.",
  },
};

function getScoreStatus(val) {
  if (val >= 4.0) return { label: "Strong", cls: "ok", tier: "strong" };
  if (val >= 3.0) return { label: "Good", cls: "", tier: "good" };
  return { label: "Needs Focus", cls: "warn", tier: "focus" };
}

function getCoachingBadgeLabel(provider) {
  if (!provider) return "AI Coaching Plan";
  if (provider.toLowerCase().includes("gemini")) return "Gemini AI Coach";
  if (provider.toLowerCase().includes("openai")) return "OpenAI Coach";
  return "AI Coach";
}

function getRoleBadgeText(user) {
  if (!user) return "";
  if (user.role === "researcher") return "Researcher";
  if (user.role === "evaluator") return "Evaluator";
  return user.account_type === "org_student" ? "Student" : "Individual";
}

function BarsRadarChart({ scores }) {
  const size = 300;
  const cx = size / 2;
  const cy = size / 2;
  const maxR = 96;
  const n = BARS_DIMS.length;
  const shortLabels = {
    Topic: "Topic",
    Content: "Content",
    Clarity: "Clarity",
    "Voice & Talk": "Voice",
    "Eye Contact": "Eye Contact",
    "Nonverbal Expressiveness": "Expression",
    "Overall Rating": "Overall",
  };

  const pointAt = (idx, val) => {
    const angle = -Math.PI / 2 + (2 * Math.PI * idx) / n;
    const r = (Math.max(0, Math.min(5, val)) / 5) * maxR;
    return [cx + r * Math.cos(angle), cy + r * Math.sin(angle)];
  };

  const ringLevels = [1, 2, 3, 4, 5];
  const dataPoints = BARS_DIMS.map((d, i) => pointAt(i, scores[d] ?? 0).join(",")).join(" ");

  return (
    <svg viewBox={`0 0 ${size} ${size}`} style={{ width: "100%", maxWidth: 320, display: "block", margin: "0 auto" }}>
      {ringLevels.map((lvl) => {
        const pts = BARS_DIMS.map((_, i) => pointAt(i, lvl).join(",")).join(" ");
        return (
          <polygon
            key={lvl}
            points={pts}
            fill="none"
            stroke={lvl === 5 ? "#cbd5e1" : "#e2e8f0"}
            strokeWidth={1}
          />
        );
      })}
      {BARS_DIMS.map((dim, i) => {
        const [x2, y2] = pointAt(i, 5);
        const [lx, ly] = pointAt(i, 5.95);
        return (
          <g key={dim}>
            <line x1={cx} y1={cy} x2={x2} y2={y2} stroke="#e2e8f0" strokeWidth={1} />
            <text
              x={lx}
              y={ly}
              textAnchor="middle"
              dominantBaseline="middle"
              fontSize="10.5"
              fontWeight="600"
              fill="#334155"
            >
              {shortLabels[dim] || dim}
            </text>
          </g>
        );
      })}
      <polygon
        points={dataPoints}
        fill="rgba(37, 99, 235, 0.22)"
        stroke="#2563eb"
        strokeWidth={2.2}
      />
      {BARS_DIMS.map((dim, i) => {
        const [px, py] = pointAt(i, scores[dim] ?? 0);
        return <circle key={dim} cx={px} cy={py} r={3.6} fill="#1d4ed8" />;
      })}
    </svg>
  );
}

export default function App() {
  // Auth state
  const [token, setToken] = useState(() => localStorage.getItem("speaksmart_token") || "");
  const [user, setUser] = useState(null);
  const [authChecking, setAuthChecking] = useState(Boolean(localStorage.getItem("speaksmart_token")));
  const [authMode, setAuthMode] = useState("login");
  const [accountCategory, setAccountCategory] = useState("individual"); // individual | student | organization
  const [orgSubRole, setOrgSubRole] = useState("researcher"); // researcher | evaluator
  const [authUsername, setAuthUsername] = useState("");
  const [authFullName, setAuthFullName] = useState("");
  const [authEmail, setAuthEmail] = useState("");
  const [authPassword, setAuthPassword] = useState("");
  const [showPassword, setShowPassword] = useState(false);
  const [authJoinCode, setAuthJoinCode] = useState("");
  const [authOrgName, setAuthOrgName] = useState("");
  const [authError, setAuthError] = useState("");
  const [showDemoHint, setShowDemoHint] = useState(false);

  const [tab, setTab] = useState("analyze");
  const [error, setError] = useState("");

  // Upload form state
  const [file, setFile] = useState(null);
  const [dragActive, setDragActive] = useState(false);
  const [participantId, setParticipantId] = useState("P01");
  const [displayName, setDisplayName] = useState("Student");
  const [studyGroup, setStudyGroup] = useState("full_speaksmart");
  const [sessionPhase, setSessionPhase] = useState("pretest");
  const [topicType, setTopicType] = useState("practiced");
  const [topicTitle, setTopicTitle] = useState("Explainable AI in Healthcare");
  const [loading, setLoading] = useState(false);

  // Results & Progress state
  const [result, setResult] = useState(null);
  const [selectedDim, setSelectedDim] = useState("Overall Rating");
  const [progress, setProgress] = useState(null);

  // 4-Step Webcam Studio state: idle -> preview -> countdown -> recording -> review
  const [webcamStep, setWebcamStep] = useState("idle");
  const [countdownNum, setCountdownNum] = useState(3);
  const [recordSeconds, setRecordSeconds] = useState(0);
  const [micLevel, setMicLevel] = useState(0);
  const [recordedFile, setRecordedFile] = useState(null);
  const [recordedPreviewUrl, setRecordedPreviewUrl] = useState("");

  const previewVideoRef = useRef(null);
  const mediaStreamRef = useRef(null);
  const mediaRecorderRef = useRef(null);
  const recordedChunksRef = useRef([]);
  const recordTimerRef = useRef(null);
  const countdownTimerRef = useRef(null);
  const audioCtxRef = useRef(null);
  const micRafRef = useRef(null);

  // Expert Review state
  const [blindedSessions, setBlindedSessions] = useState([]);
  const [selectedBlind, setSelectedBlind] = useState(null);
  const [raterName, setRaterName] = useState("Faculty Rater 1");
  const [raterNotes, setRaterNotes] = useState("");
  const [humanScores, setHumanScores] = useState(
    Object.fromEntries(BARS_DIMS.map((d) => [d, 3.5]))
  );
  const [agreement, setAgreement] = useState(null);

  // Study Analytics & Organization Hub state
  const [ittSummary, setIttSummary] = useState(null);
  const [orgOverview, setOrgOverview] = useState(null);
  const [copiedCode, setCopiedCode] = useState(false);
  const [participants, setParticipants] = useState([]);
  const [sessions, setSessions] = useState([]);

  function applyUserProfile(u) {
    setUser(u);
    setParticipantId(u.username.toUpperCase());
    setDisplayName(u.full_name || u.username);
    setStudyGroup(u.study_group || "full_speaksmart");
    if (u.role === "evaluator") {
      setRaterName(u.full_name || u.username);
      setTab("validate");
    } else if (u.role !== "researcher" && (tab === "validate" || tab === "study")) {
      setTab("analyze");
    }
  }

  function handleLogoutClient() {
    closeWebcamStudio();
    localStorage.removeItem("speaksmart_token");
    setToken("");
    setUser(null);
    setResult(null);
    setProgress(null);
    setSessions([]);
    setOrgOverview(null);
    setTab("analyze");
  }

  async function apiFetch(path, options = {}) {
    const headers = { ...(options.headers || {}) };
    if (token) headers.Authorization = `Bearer ${token}`;
    const res = await fetch(`${API}${path}`, { ...options, headers });
    if (res.status === 401) {
      handleLogoutClient();
      throw new Error("Session expired. Please log in again.");
    }
    return res;
  }

  useEffect(() => {
    if (!token) {
      setAuthChecking(false);
      return;
    }
    fetch(`${API}/api/auth/me`, {
      headers: { Authorization: `Bearer ${token}` },
    })
      .then((r) => (r.ok ? r.json() : Promise.reject()))
      .then((data) => {
        applyUserProfile(data.user);
      })
      .catch(() => {
        handleLogoutClient();
      })
      .finally(() => setAuthChecking(false));
  }, []);

  async function refreshAll() {
    if (!token || !user) return;
    try {
      if (user.role === "evaluator") {
        const bData = await apiFetch("/api/blinded/queue").then((r) => r.json());
        setBlindedSessions(bData.sessions || []);
        return;
      }

      const reqs = [
        apiFetch("/api/sessions").then((r) => r.json()),
        apiFetch("/api/progress/me").then((r) => r.json()),
      ];
      if (user.role === "researcher") {
        reqs.push(
          apiFetch("/api/blinded/queue").then((r) => r.json()),
          apiFetch("/api/validation/agreement").then((r) => r.json()),
          apiFetch("/api/study/itt-summary").then((r) => r.json()),
          apiFetch("/api/participants").then((r) => r.json()),
          apiFetch("/api/organization/overview").then((r) => r.json())
        );
      }
      const results = await Promise.all(reqs);
      setSessions(results[0].sessions || []);
      setProgress(results[1]);
      if (user.role === "researcher") {
        setBlindedSessions(results[2].sessions || []);
        setAgreement(results[3]);
        setIttSummary(results[4]);
        setParticipants(results[5].participants || []);
        setOrgOverview(results[6]);
      }
    } catch {
      // Backend may be starting
    }
  }

  useEffect(() => {
    if (user) refreshAll();
  }, [tab, user]);

  useEffect(() => {
    if (
      (webcamStep === "preview" || webcamStep === "countdown" || webcamStep === "recording") &&
      previewVideoRef.current &&
      mediaStreamRef.current
    ) {
      previewVideoRef.current.srcObject = mediaStreamRef.current;
    }
  }, [webcamStep]);

  useEffect(() => {
    return () => {
      stopMediaTracks();
      if (recordedPreviewUrl) URL.revokeObjectURL(recordedPreviewUrl);
    };
  }, []);

  function stopMediaTracks() {
    if (recordTimerRef.current) {
      clearInterval(recordTimerRef.current);
      recordTimerRef.current = null;
    }
    if (countdownTimerRef.current) {
      clearInterval(countdownTimerRef.current);
      countdownTimerRef.current = null;
    }
    if (micRafRef.current) {
      cancelAnimationFrame(micRafRef.current);
      micRafRef.current = null;
    }
    if (audioCtxRef.current) {
      try {
        audioCtxRef.current.close();
      } catch {
        // Ignore close errors
      }
      audioCtxRef.current = null;
    }
    if (mediaStreamRef.current) {
      mediaStreamRef.current.getTracks().forEach((track) => track.stop());
      mediaStreamRef.current = null;
    }
    if (previewVideoRef.current) {
      previewVideoRef.current.srcObject = null;
    }
    setMicLevel(0);
  }

  function closeWebcamStudio() {
    if (mediaRecorderRef.current && mediaRecorderRef.current.state !== "inactive") {
      mediaRecorderRef.current._discard = true;
      mediaRecorderRef.current.stop();
    }
    stopMediaTracks();
    if (recordedPreviewUrl) {
      URL.revokeObjectURL(recordedPreviewUrl);
      setRecordedPreviewUrl("");
    }
    setRecordedFile(null);
    setRecordSeconds(0);
    setWebcamStep("idle");
  }

  function startMicMeter(stream) {
    try {
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      if (!AudioCtx) return;
      const ctx = new AudioCtx();
      audioCtxRef.current = ctx;
      const source = ctx.createMediaStreamSource(stream);
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 256;
      source.connect(analyser);
      const dataArray = new Uint8Array(analyser.frequencyBinCount);

      const tick = () => {
        if (!audioCtxRef.current) return;
        analyser.getByteTimeDomainData(dataArray);
        let sumSq = 0;
        for (let i = 0; i < dataArray.length; i++) {
          const norm = (dataArray[i] - 128) / 128;
          sumSq += norm * norm;
        }
        const rms = Math.sqrt(sumSq / dataArray.length);
        setMicLevel(Math.min(100, Math.round(rms * 350)));
        micRafRef.current = requestAnimationFrame(tick);
      };
      micRafRef.current = requestAnimationFrame(tick);
    } catch {
      // Ignore AudioContext restriction errors
    }
  }

  async function openWebcamPreview() {
    setError("");
    if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === "undefined") {
      setError("Webcam recording is not supported in this browser.");
      return;
    }
    closeWebcamStudio();
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: true });
      mediaStreamRef.current = stream;
      setRecordSeconds(0);
      setWebcamStep("preview");
      startMicMeter(stream);
    } catch (err) {
      stopMediaTracks();
      setWebcamStep("idle");
      setError(`Could not access webcam/microphone: ${err.message}`);
    }
  }

  function beginCountdownAndRecord() {
    if (!mediaStreamRef.current) return;
    setCountdownNum(3);
    setWebcamStep("countdown");
    let count = 3;
    countdownTimerRef.current = setInterval(() => {
      count -= 1;
      if (count > 0) {
        setCountdownNum(count);
      } else {
        clearInterval(countdownTimerRef.current);
        countdownTimerRef.current = null;
        startMediaRecorder();
      }
    }, 1000);
  }

  function startMediaRecorder() {
    const stream = mediaStreamRef.current;
    if (!stream) return;
    recordedChunksRef.current = [];
    setRecordSeconds(0);

    const preferredTypes = [
      "video/webm;codecs=vp9,opus",
      "video/webm;codecs=vp8,opus",
      "video/webm",
    ];
    const mimeType = preferredTypes.find((t) => MediaRecorder.isTypeSupported(t)) || "";
    const recorder = mimeType ? new MediaRecorder(stream, { mimeType }) : new MediaRecorder(stream);
    recorder._discard = false;
    mediaRecorderRef.current = recorder;

    recorder.ondataavailable = (ev) => {
      if (ev.data && ev.data.size > 0) {
        recordedChunksRef.current.push(ev.data);
      }
    };

    recorder.onstop = () => {
      const chunks = recordedChunksRef.current;
      const discard = recorder._discard;
      stopMediaTracks();
      if (discard || chunks.length === 0) return;

      const blobType = recorder.mimeType || "video/webm";
      const blob = new Blob(chunks, { type: blobType });
      const clipFile = new File([blob], `webcam_${Date.now()}.webm`, { type: blobType });
      const url = URL.createObjectURL(blob);
      setRecordedFile(clipFile);
      setRecordedPreviewUrl(url);
      setWebcamStep("review");
    };

    recorder.start(250);
    setWebcamStep("recording");
    recordTimerRef.current = setInterval(() => {
      setRecordSeconds((s) => s + 1);
    }, 1000);
  }

  function stopStudioRecording() {
    const recorder = mediaRecorderRef.current;
    if (recorder && recorder.state !== "inactive") {
      recorder.stop();
    } else {
      stopMediaTracks();
    }
  }

  function useRecordedClip() {
    if (recordedFile) {
      setFile(recordedFile);
    }
    if (recordedPreviewUrl) {
      URL.revokeObjectURL(recordedPreviewUrl);
      setRecordedPreviewUrl("");
    }
    setRecordedFile(null);
    setWebcamStep("idle");
  }

  async function handleAuthSubmit(e) {
    e.preventDefault();
    setAuthError("");
    try {
      const endpoint = authMode === "login" ? "/api/auth/login" : "/api/auth/register";
      let payload;
      if (authMode === "login") {
        payload = { username: authUsername, password: authPassword };
      } else {
        const acctType =
          accountCategory === "individual"
            ? "individual"
            : accountCategory === "student"
            ? "org_student"
            : orgSubRole;
        payload = {
          account_type: acctType,
          full_name: authFullName,
          email: authEmail,
          username: authUsername,
          password: authPassword,
          join_code: acctType === "org_student" || acctType === "evaluator" ? authJoinCode : "",
          organization_name: acctType === "researcher" ? authOrgName : "",
        };
      }
      const res = await fetch(`${API}${endpoint}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Authentication failed");
      localStorage.setItem("speaksmart_token", data.token);
      setToken(data.token);
      applyUserProfile(data.user);
      setAuthPassword("");
    } catch (err) {
      setAuthError(err.message);
    }
  }

  async function handleLogout() {
    try {
      await apiFetch("/api/auth/logout", { method: "POST" });
    } catch {
      // Ignore logout network errors
    }
    handleLogoutClient();
  }

  async function submitVideoForAnalysis(videoFile) {
    setError("");
    if (!videoFile) {
      setError("Please choose or record a presentation video (.mp4, .webm, or .mov).");
      return;
    }
    setLoading(true);
    try {
      const fd = new FormData();
      fd.append("video", videoFile);
      const isResearcher = user?.role === "researcher";
      fd.append("participant_id", isResearcher ? participantId : (user?.username || "P01").toUpperCase());
      fd.append("display_name", isResearcher ? displayName : (user?.full_name || "Student"));
      fd.append("study_group", isResearcher ? studyGroup : (user?.study_group || "full_speaksmart"));
      fd.append("session_phase", isResearcher ? sessionPhase : "practice");
      fd.append("topic_type", isResearcher ? topicType : "practiced");
      fd.append("topic_title", topicTitle);

      const res = await apiFetch("/api/analyze", { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Analysis failed");
      setResult(data);
      setSelectedDim("Overall Rating");
      refreshAll();
    } catch (err) {
      setError(err.message);
      window.scrollTo({ top: 0, behavior: "smooth" });
    } finally {
      setLoading(false);
    }
  }

  async function handleAnalyze(e) {
    e.preventDefault();
    await submitVideoForAnalysis(file);
  }

  function handleDrop(e) {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);
    if (webcamStep !== "idle" || loading) return;
    const dropped = e.dataTransfer?.files?.[0];
    if (dropped) setFile(dropped);
  }

  async function handleHumanRating(e) {
    e.preventDefault();
    setError("");
    if (!selectedBlind) return;
    try {
      const res = await apiFetch("/api/blinded/rate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          session_id: selectedBlind.session_id,
          rater_name: raterName,
          scores: humanScores,
          notes: raterNotes,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Failed to save rating");
      if (data.agreement) setAgreement(data.agreement);
      setRaterNotes("");
      alert(`Blinded rating saved for ${selectedBlind.blind_code}!`);
      refreshAll();
    } catch (err) {
      setError(err.message);
    }
  }

  async function handleExportStudyData() {
    setError("");
    try {
      const res = await apiFetch("/api/analytics/export");
      if (!res.ok) throw new Error("Failed to export study data.");
      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "speaksmart_ieee_study_export.json";
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
    } catch (err) {
      setError(err.message);
    }
  }

  async function handleCopyJoinCode(code) {
    try {
      await navigator.clipboard.writeText(code);
      setCopiedCode(true);
      setTimeout(() => setCopiedCode(false), 1800);
    } catch {
      // Fallback ignored
    }
  }

  async function markWithdrawn(p) {
    const reason = prompt(`Withdrawal reason for ${p.participant_id}:`, "Scheduling conflict");
    if (reason === null) return;
    await apiFetch("/api/participants", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        participant_id: p.participant_id,
        display_name: p.display_name,
        study_group: p.study_group,
        status: "withdrawn",
        withdrawal_reason: reason,
      }),
    });
    refreshAll();
  }

  if (authChecking) {
    return (
      <div className="auth-shell">
        <div className="auth-card" style={{ textAlign: "center" }}>
          <h2 style={{ marginTop: 0 }}>SPEAKSMART</h2>
          <p style={{ color: "#475569", margin: 0 }}>Restoring your session...</p>
        </div>
      </div>
    );
  }

  if (!user) {
    return (
      <div className="auth-shell">
        <div className="auth-card">
          <h1 style={{ margin: "0 0 4px", fontSize: "1.5rem", color: "#0f172a" }}>SPEAKSMART</h1>
          <p style={{ margin: "0 0 16px", fontSize: "0.88rem", color: "#475569" }}>
            AI presentation coaching &amp; evaluation.
          </p>

          <div className="auth-tabs">
            <button
              type="button"
              className={authMode === "login" ? "active" : ""}
              onClick={() => {
                setAuthMode("login");
                setAuthError("");
              }}
            >
              Sign In
            </button>
            <button
              type="button"
              className={authMode === "register" ? "active" : ""}
              onClick={() => {
                setAuthMode("register");
                setAuthError("");
              }}
            >
              Create Account
            </button>
          </div>

          {authError && <div className="error-banner">{authError}</div>}

          <form onSubmit={handleAuthSubmit}>
            {authMode === "register" && (
              <>
                <label>Account Type</label>
                <div className="auth-type-tabs">
                  <button
                    type="button"
                    className={`auth-type-btn ${accountCategory === "individual" ? "active" : ""}`}
                    onClick={() => setAccountCategory("individual")}
                  >
                    <strong>Individual</strong>
                    <span>Personal Practice</span>
                  </button>
                  <button
                    type="button"
                    className={`auth-type-btn ${accountCategory === "student" ? "active" : ""}`}
                    onClick={() => setAccountCategory("student")}
                  >
                    <strong>Student</strong>
                    <span>Join Organization</span>
                  </button>
                  <button
                    type="button"
                    className={`auth-type-btn ${accountCategory === "organization" ? "active" : ""}`}
                    onClick={() => setAccountCategory("organization")}
                  >
                    <strong>Organization</strong>
                    <span>Researcher / Evaluator</span>
                  </button>
                </div>

                {accountCategory === "organization" && (
                  <div style={{ marginBottom: 12 }}>
                    <label>Organization Role</label>
                    <select value={orgSubRole} onChange={(e) => setOrgSubRole(e.target.value)}>
                      <option value="researcher">Researcher / Study Admin</option>
                      <option value="evaluator">Blinded Evaluator</option>
                    </select>
                  </div>
                )}

                <div style={{ marginBottom: 12 }}>
                  <label>Full Name</label>
                  <input
                    value={authFullName}
                    onChange={(e) => setAuthFullName(e.target.value)}
                    placeholder="e.g., Abhilash Sharma"
                    required
                  />
                </div>

                {accountCategory === "organization" && orgSubRole === "researcher" && (
                  <div style={{ marginBottom: 12 }}>
                    <label>Organization Name</label>
                    <input
                      value={authOrgName}
                      onChange={(e) => setAuthOrgName(e.target.value)}
                      placeholder="e.g., School of Engineering"
                      required
                    />
                  </div>
                )}

                {(accountCategory === "student" ||
                  (accountCategory === "organization" && orgSubRole === "evaluator")) && (
                  <div style={{ marginBottom: 12 }}>
                    <label>
                      Organization Join Code{accountCategory === "organization" ? " (Optional)" : ""}
                    </label>
                    <input
                      value={authJoinCode}
                      onChange={(e) => setAuthJoinCode(e.target.value.toUpperCase())}
                      placeholder="e.g., DEMO-2026"
                      required={accountCategory === "student"}
                    />
                    {accountCategory === "student" && (
                      <div style={{ fontSize: "0.76rem", color: "#64748b", marginTop: 4 }}>
                        Your organization&apos;s study group is assigned automatically upon signup.
                      </div>
                    )}
                  </div>
                )}

                <div style={{ marginBottom: 12 }}>
                  <label>Email</label>
                  <input
                    type="email"
                    value={authEmail}
                    onChange={(e) => setAuthEmail(e.target.value)}
                    placeholder="you@example.com"
                    required
                  />
                </div>
              </>
            )}

            <div style={{ marginBottom: 12 }}>
              <label>{authMode === "login" ? "Email or Username" : "Username"}</label>
              <input
                value={authUsername}
                onChange={(e) => setAuthUsername(e.target.value)}
                placeholder={authMode === "login" ? "Enter email or username" : "e.g., abhilash"}
                required
              />
            </div>

            <div style={{ marginBottom: 16 }}>
              <label>Password</label>
              <div className="pw-wrap">
                <input
                  type={showPassword ? "text" : "password"}
                  value={authPassword}
                  onChange={(e) => setAuthPassword(e.target.value)}
                  placeholder={authMode === "register" ? "Minimum 8 characters" : "Enter password"}
                  minLength={authMode === "register" ? 8 : 1}
                  required
                />
                <button
                  type="button"
                  className="pw-toggle"
                  onClick={() => setShowPassword((s) => !s)}
                >
                  {showPassword ? "Hide" : "Show"}
                </button>
              </div>
            </div>

            <button className="btn" type="submit" style={{ width: "100%" }}>
              {authMode === "login" ? "Sign In to SPEAKSMART" : "Create Account"}
            </button>
          </form>
        </div>

        <div className="demo-toggle-wrap">
          <button
            type="button"
            className="demo-toggle-btn"
            onClick={() => setShowDemoHint((s) => !s)}
          >
            Demo credentials
          </button>
          {showDemoHint && (
            <div className="demo-drawer">
              Researcher: <code>admin</code> / <code>speaksmart123</code> &bull; Demo Join Code:{" "}
              <code>DEMO-2026</code>
            </div>
          )}
        </div>
      </div>
    );
  }

  const activeScores = result ? result.visible_scores || result.scores || {} : {};
  const activeShap = result ? result.visible_shap || result.shap_explanations || {} : {};
  const activeMods = result ? result.visible_modalities || result.modality_contributions || {} : {};
  const overallVal = activeScores["Overall Rating"] ?? 0;
  const overallStatus = getScoreStatus(overallVal);

  const skillPairs = SKILL_DIMS.map((d) => [d, activeScores[d] ?? 0]);
  const sortedSkills = [...skillPairs].sort((a, b) => a[1] - b[1]);
  const weakestSkill = sortedSkills[0] || ["—", 0];
  const strongestSkill = sortedSkills[sortedSkills.length - 1] || ["—", 0];
  const skillAvg = skillPairs.reduce((acc, [, v]) => acc + v, 0) / Math.max(1, skillPairs.length);
  const scoreSpread = strongestSkill[1] - weakestSkill[1];

  const selectedVal = activeScores[selectedDim] ?? 0;
  const selectedStatus = getScoreStatus(selectedVal);
  const selectedTip = QUICK_TIPS[selectedDim]?.[selectedStatus.tier] || QUICK_TIPS["Overall Rating"].good;

  const isOrgStudent = user.account_type === "org_student";
  const orgNameDisplay = user.organization_name || "Organization";

  return (
    <div>
      <header className="topbar">
        <div>
          <h1>SPEAKSMART</h1>
          <p>Explainable AI Presentation Coach</p>
        </div>
        <nav className="nav">
          {user.role !== "evaluator" && (
            <button className={tab === "analyze" ? "active" : ""} onClick={() => setTab("analyze")}>
              Analyze
            </button>
          )}
          {(user.role === "researcher" || user.role === "evaluator") && (
            <button className={tab === "validate" ? "active" : ""} onClick={() => setTab("validate")}>
              Expert Review
            </button>
          )}
          {user.role === "researcher" && (
            <button className={tab === "study" ? "active" : ""} onClick={() => setTab("study")}>
              Study Analytics
            </button>
          )}
          {user.role !== "evaluator" && (
            <button className={tab === "history" ? "active" : ""} onClick={() => setTab("history")}>
              History
            </button>
          )}
        </nav>
        <div className="user-pill">
          <span>{user.full_name}</span>
          <span className={`badge ${user.role === "researcher" ? "warn" : "ok"}`}>
            {getRoleBadgeText(user)}
          </span>
          <button
            type="button"
            className="btn secondary"
            style={{ padding: "5px 10px", fontSize: "0.78rem" }}
            onClick={handleLogout}
          >
            Logout
          </button>
        </div>
      </header>

      <main className="container">
        {error && <div className="error-banner">{error}</div>}

        {/* TAB 1: ANALYZE */}
        {tab === "analyze" && user.role !== "evaluator" && (
          <>
            {isOrgStudent && (
              <div className="info-banner no-print">
                {user.study_group === "full_speaksmart" && (
                  <>
                    <strong>Joined: {orgNameDisplay}</strong> &middot; Full AI Coaching
                  </>
                )}
                {user.study_group === "generic_control" && (
                  <>
                    <strong>Joined: {orgNameDisplay}</strong> &middot; Scores &amp; General Guide &mdash; You&apos;ll
                    receive your 7 skill scores and a standard improvement checklist after each recording.
                  </>
                )}
                {user.study_group === "waitlist" && (
                  <>
                    <strong>Joined: {orgNameDisplay}</strong> &middot; Baseline Evaluation
                  </>
                )}
              </div>
            )}

            <form className="card no-print" onSubmit={handleAnalyze}>
              <h2>Analyze a Presentation</h2>

              {user.role === "researcher" && (
                <div className="pilot-controls-bar">
                  <div className="pilot-controls-title">Pilot Study Controls</div>
                  <div className="grid-2" style={{ marginBottom: 10 }}>
                    <div>
                      <label>Participant ID</label>
                      <input value={participantId} onChange={(e) => setParticipantId(e.target.value)} required />
                    </div>
                    <div>
                      <label>Presenter Name</label>
                      <input value={displayName} onChange={(e) => setDisplayName(e.target.value)} required />
                    </div>
                  </div>
                  <div className="grid-3">
                    <div>
                      <label>Study Group</label>
                      <select value={studyGroup} onChange={(e) => setStudyGroup(e.target.value)}>
                        <option value="full_speaksmart">Full Coaching</option>
                        <option value="generic_control">General Guide</option>
                        <option value="waitlist">Waitlist</option>
                      </select>
                    </div>
                    <div>
                      <label>Assessment Phase</label>
                      <select value={sessionPhase} onChange={(e) => setSessionPhase(e.target.value)}>
                        <option value="pretest">Pre-test (Baseline)</option>
                        <option value="practice">Practice Attempt</option>
                        <option value="posttest">Post-test (Final)</option>
                      </select>
                    </div>
                    <div>
                      <label>Topic Familiarity</label>
                      <select value={topicType} onChange={(e) => setTopicType(e.target.value)}>
                        <option value="practiced">Practiced Topic</option>
                        <option value="unfamiliar">Unfamiliar Transfer Topic</option>
                      </select>
                    </div>
                  </div>
                </div>
              )}

              <div style={{ marginBottom: 14 }}>
                <label>Presentation Topic</label>
                <input
                  value={topicTitle}
                  onChange={(e) => setTopicTitle(e.target.value)}
                  placeholder="e.g., Explainable AI in Healthcare"
                  required
                />
              </div>

              <div className="upload-row">
                <div
                  className={`upload-dropzone ${dragActive ? "drag-active" : ""}`}
                  onDragOver={(e) => {
                    e.preventDefault();
                    setDragActive(true);
                  }}
                  onDragLeave={() => setDragActive(false)}
                  onDrop={handleDrop}
                >
                  <div>
                    <div style={{ fontWeight: 600, fontSize: "0.92rem", color: "#0f172a" }}>
                      {file ? `Selected: ${file.name}` : "Drop your presentation video here or click to browse"}
                    </div>
                    <div style={{ fontSize: "0.8rem", color: "#64748b", marginTop: 2 }}>
                      .mp4, .webm, or .mov
                    </div>
                  </div>
                  <span className="badge">Browse</span>
                  <input
                    type="file"
                    accept="video/mp4,video/webm,video/quicktime,.mp4,.webm,.mov"
                    onChange={(e) => setFile(e.target.files?.[0] || null)}
                    disabled={webcamStep !== "idle" || loading}
                  />
                </div>

                <div className="upload-actions">
                  <button
                    className="btn secondary"
                    type="button"
                    onClick={openWebcamPreview}
                    disabled={loading || webcamStep !== "idle"}
                  >
                    Record with Webcam
                  </button>
                  <button className="btn" type="submit" disabled={loading || webcamStep !== "idle"}>
                    {loading ? "Analyzing..." : "Analyze Presentation"}
                  </button>
                </div>
              </div>

              {loading && (
                <div className="loading-banner">
                  <span className="spinner" />
                  <span>Analyzing your presentation...</span>
                </div>
              )}

              {/* 4-Step Webcam Studio */}
              {webcamStep !== "idle" && (
                <div className="webcam-panel">
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 10 }}>
                    <strong style={{ fontSize: "0.92rem", color: "#0f172a" }}>
                      {webcamStep === "preview" && "Camera Studio — Adjust framing & check microphone"}
                      {webcamStep === "countdown" && "Get ready..."}
                      {webcamStep === "recording" && "Recording in progress"}
                      {webcamStep === "review" && "Review Recorded Clip"}
                    </strong>
                    {webcamStep === "recording" && (
                      <span className="rec-badge">
                        <span className="rec-dot" />
                        REC {Math.floor(recordSeconds / 60)}:{String(recordSeconds % 60).padStart(2, "0")}
                      </span>
                    )}
                  </div>

                  {(webcamStep === "preview" || webcamStep === "countdown" || webcamStep === "recording") && (
                    <>
                      <div className="studio-video-wrap mirrored">
                        <video ref={previewVideoRef} autoPlay muted playsInline />
                        {webcamStep === "preview" && (
                          <div className="framing-guide">
                            <div className="framing-silhouette" />
                          </div>
                        )}
                        {webcamStep === "countdown" && (
                          <div className="countdown-overlay">{countdownNum}</div>
                        )}
                      </div>
                      <div className="mic-meter-row">
                        <span>Mic Level</span>
                        <div className="mic-meter-track">
                          <div className="mic-meter-fill" style={{ width: `${micLevel}%` }} />
                        </div>
                      </div>
                      <div style={{ display: "flex", gap: 10, marginTop: 12 }}>
                        {webcamStep === "preview" && (
                          <button type="button" className="btn danger" onClick={beginCountdownAndRecord}>
                            Start Recording
                          </button>
                        )}
                        {webcamStep === "recording" && (
                          <button type="button" className="btn danger" onClick={stopStudioRecording}>
                            Stop Recording
                          </button>
                        )}
                        <button type="button" className="btn secondary" onClick={closeWebcamStudio}>
                          Cancel
                        </button>
                      </div>
                    </>
                  )}

                  {webcamStep === "review" && recordedPreviewUrl && (
                    <>
                      <div className="studio-video-wrap">
                        <video controls src={recordedPreviewUrl} />
                      </div>
                      <div style={{ display: "flex", gap: 10, marginTop: 12, flexWrap: "wrap" }}>
                        <button type="button" className="btn" onClick={useRecordedClip}>
                          Use This Recording
                        </button>
                        <button type="button" className="btn secondary" onClick={openWebcamPreview}>
                          Re-record
                        </button>
                        <button type="button" className="btn secondary" onClick={closeWebcamStudio}>
                          Cancel
                        </button>
                      </div>
                    </>
                  )}
                </div>
              )}
            </form>

            {result && (
              <>
                <div
                  className="info-banner"
                  style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 12, flexWrap: "wrap" }}
                >
                  <div>
                    <strong>{result.topic_title || "Presentation Report"}</strong> &bull;{" "}
                    {result.duration_sec?.toFixed(1)}s
                  </div>
                  {!result.scores_hidden_for_trial && (
                    <button
                      className="btn secondary no-print"
                      type="button"
                      onClick={() => window.print()}
                    >
                      Print / Save PDF Report
                    </button>
                  )}
                </div>

                {result.scores_hidden_for_trial ? (
                  <div className="card" style={{ borderLeft: "4px solid #16a34a", background: "#f0fdf4" }}>
                    <h2 style={{ color: "#166534" }}>Recording saved for evaluation</h2>
                    <p style={{ color: "#166534", margin: 0 }}>
                      Your organization has received your submission; personalized AI coaching will unlock once the
                      evaluation phase ends.
                    </p>
                  </div>
                ) : (
                  <>
                    <div className="card">
                      <h2>Presentation Scorecard</h2>
                      <div className="scores-layout">
                        <div
                          className={`overall-card ${selectedDim === "Overall Rating" ? "selected" : ""}`}
                          onClick={() => setSelectedDim("Overall Rating")}
                        >
                          <div>
                            <div className="overall-label">Overall Score</div>
                            <div className="overall-val">{overallVal.toFixed(2)}</div>
                            <div className="overall-sub">/ 5.00</div>
                          </div>
                          <div>
                            <span className={`badge ${overallStatus.cls}`} style={{ marginBottom: 10 }}>
                              {overallStatus.label}
                            </span>
                            <div className="bar-bg">
                              <div className="bar-fill" style={{ width: `${(overallVal / 5) * 100}%` }} />
                            </div>
                          </div>
                        </div>

                        <div className="grid-skills">
                          {SKILL_DIMS.map((dim) => {
                            const val = activeScores[dim] ?? 0;
                            const st = getScoreStatus(val);
                            return (
                              <div
                                key={dim}
                                className={`score-tile ${selectedDim === dim ? "selected" : ""}`}
                                onClick={() => setSelectedDim(dim)}
                              >
                                <div className="dim">{dim}</div>
                                <div className="val">{val.toFixed(2)} / 5</div>
                                <div style={{ marginBottom: 6 }}>
                                  <span className={`badge ${st.cls}`}>{st.label}</span>
                                </div>
                                <div className="bar-bg">
                                  <div className="bar-fill" style={{ width: `${(val / 5) * 100}%` }} />
                                </div>
                              </div>
                            );
                          })}
                        </div>
                      </div>

                      <div className="quick-tip-box">
                        <strong>Quick Tip for {selectedDim} ({selectedStatus.label}):</strong> {selectedTip}
                      </div>
                    </div>

                    {result.delivery_metrics && (
                      <div className="delivery-strip">
                        <div className="delivery-stat">
                          <div className="delivery-stat-label">Speaking Pace</div>
                          <div className="delivery-stat-val">{result.delivery_metrics.wpm ?? "—"} WPM</div>
                        </div>
                        <div className="delivery-stat">
                          <div className="delivery-stat-label">Eye Contact</div>
                          <div className="delivery-stat-val">
                            {Math.round((result.delivery_metrics.eye_contact_ratio ?? 0) * 100)}%
                          </div>
                        </div>
                        <div className="delivery-stat">
                          <div className="delivery-stat-label">Topic Match</div>
                          <div className="delivery-stat-val" style={{ display: "flex", alignItems: "center", gap: 8 }}>
                            <span>{Math.round((result.delivery_metrics.topic_similarity ?? 0) * 100)}%</span>
                            {result.topic_mismatch && <span className="badge err">Off-Topic</span>}
                          </div>
                        </div>
                        <div className="delivery-stat">
                          <div className="delivery-stat-label">Video Length</div>
                          <div className="delivery-stat-val">{result.duration_sec?.toFixed(1)}s</div>
                        </div>
                      </div>
                    )}

                    <div className="card">
                      <h2>Presentation Skill Profile</h2>
                      <div className="radar-layout">
                        <BarsRadarChart scores={activeScores} />
                        <div className="kpi-grid">
                          <div className="kpi-box">
                            <div className="kpi-label">Skill Average</div>
                            <div className="kpi-value">{skillAvg.toFixed(2)} / 5</div>
                          </div>
                          <div className="kpi-box">
                            <div className="kpi-label">Strongest Skill</div>
                            <div className="kpi-value">{strongestSkill[0]}</div>
                            <div className="kpi-sub">{strongestSkill[1].toFixed(2)} / 5</div>
                          </div>
                          <div className="kpi-box">
                            <div className="kpi-label">Priority Focus</div>
                            <div className="kpi-value">{weakestSkill[0]}</div>
                            <div className="kpi-sub">{weakestSkill[1].toFixed(2)} / 5</div>
                          </div>
                          <div className="kpi-box">
                            <div className="kpi-label">Score Spread</div>
                            <div className="kpi-value">{scoreSpread.toFixed(2)}</div>
                          </div>
                        </div>
                      </div>
                    </div>

                    {Object.keys(activeShap).length > 0 && (
                      <div className="grid-2">
                        <div className="card">
                          <h3>What Helped &amp; What Held You Back: {selectedDim}</h3>
                          <p style={{ fontSize: "0.82rem", color: "#64748b", marginTop: 0 }}>
                            Key delivery drivers
                          </p>
                          {(activeShap[selectedDim] || []).map((item, idx) => {
                            const pct = Math.min(100, Math.abs(item.shap_value) * 280);
                            return (
                              <div className="shap-row" key={idx}>
                                <span>{item.label}</span>
                                <div className="shap-bar-wrap">
                                  <div
                                    className={item.direction === "positive" ? "shap-bar-pos" : "shap-bar-neg"}
                                    style={{ width: `${Math.max(8, pct)}%` }}
                                  />
                                </div>
                                <strong style={{ color: item.direction === "positive" ? "#15803d" : "#b91c1c" }}>
                                  {item.shap_value >= 0 ? `+${item.shap_value}` : item.shap_value}
                                </strong>
                              </div>
                            );
                          })}
                        </div>

                        <div className="card">
                          <h3>Signal Breakdown: {selectedDim}</h3>
                          <p style={{ fontSize: "0.82rem", color: "#64748b", marginTop: 0 }}>
                            Modality weights
                          </p>
                          {Object.entries(activeMods[selectedDim] || {}).map(([mod, pct]) => (
                            <div className="shap-row" key={mod}>
                              <strong>{SIGNAL_LABELS[mod] || mod}</strong>
                              <div className="shap-bar-wrap">
                                <div className="bar-fill" style={{ width: `${pct}%` }} />
                              </div>
                              <span>{pct}%</span>
                            </div>
                          ))}
                        </div>
                      </div>
                    )}
                  </>
                )}

                {result.coaching && !result.scores_hidden_for_trial && (
                  <div className="card">
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 10, flexWrap: "wrap", marginBottom: 14 }}>
                      <h2 style={{ margin: 0 }}>
                        {result.coaching.mode === "generic_control" ? "General Presentation Checklist" : "GROW Coaching Plan"}
                      </h2>
                      <span className="badge ok">{getCoachingBadgeLabel(result.coaching.provider)}</span>
                    </div>
                    <div className="grow-grid">
                      <div className="grow-card">
                        <div className="grow-card-title">Goal</div>
                        <p>{result.coaching.goal}</p>
                      </div>
                      <div className="grow-card">
                        <div className="grow-card-title">Current Reality</div>
                        <p>{result.coaching.reality}</p>
                      </div>
                      <div className="grow-card">
                        <div className="grow-card-title">Actionable Options</div>
                        <ul style={{ margin: "4px 0 0 18px", padding: 0, fontSize: "0.9rem", lineHeight: 1.5, color: "#1e293b" }}>
                          {(result.coaching.options || []).map((opt, i) => (
                            <li key={i} style={{ marginBottom: 4 }}>{opt}</li>
                          ))}
                        </ul>
                      </div>
                      <div className="grow-card">
                        <div className="grow-card-title">Next Step</div>
                        <p>{result.coaching.will}</p>
                      </div>
                    </div>
                  </div>
                )}

                {result.transcript && !result.scores_hidden_for_trial && (
                  <div className="card">
                    <h3>Speech Transcript</h3>
                    <p style={{ margin: 0, lineHeight: 1.6, color: "#334155" }}>{result.transcript}</p>
                  </div>
                )}
              </>
            )}

            {progress && progress.total_completed >= 2 && (
              <div className="card">
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 10, flexWrap: "wrap", marginBottom: 12 }}>
                  <h2 style={{ margin: 0 }}>My Improvement Over Time</h2>
                  <span className="badge">{progress.total_completed} attempts</span>
                </div>
                <div className="progress-grid">
                  {BARS_DIMS.map((dim) => {
                    const base = progress.baseline?.[dim] ?? 0;
                    const lat = progress.latest?.[dim] ?? 0;
                    const delta = progress.deltas?.[dim] ?? 0;
                    const deltaCls = delta > 0 ? "ok" : delta < 0 ? "err" : "";
                    const deltaStr = delta > 0 ? `+${delta.toFixed(2)}` : delta.toFixed(2);
                    return (
                      <div className="progress-tile" key={dim}>
                        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 6 }}>
                          <strong style={{ fontSize: "0.85rem", color: "#0f172a" }}>{dim}</strong>
                          <span className={`badge ${deltaCls}`}>{deltaStr}</span>
                        </div>
                        <div style={{ fontSize: "0.82rem", color: "#475569" }}>
                          First: <strong>{base.toFixed(2)}</strong> &rarr; Latest: <strong>{lat.toFixed(2)}</strong>
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>
            )}
          </>
        )}

        {/* TAB 2: EXPERT REVIEW (RESEARCHER & EVALUATOR) */}
        {tab === "validate" && (user.role === "researcher" || user.role === "evaluator") && (
          <>
            <div className="info-banner">
              <strong>Blinded Review Mode</strong> &mdash; Presenter names, study groups, and AI scores are hidden to
              ensure unbiased scoring. Watch each recording and rate all 7 skills from 1.0 to 5.0.
            </div>

            <div className="card">
              <h2>Blinded Expert Review</h2>
              <div className="grid-2">
                <div className="table-wrap">
                  <h3>Recordings Available for Review</h3>
                  {blindedSessions.length === 0 ? (
                    <p style={{ color: "#64748b" }}>No completed recordings available yet.</p>
                  ) : (
                    <table>
                      <thead>
                        <tr>
                          <th>Code</th>
                          <th>Topic</th>
                          <th>Reviews</th>
                          <th></th>
                        </tr>
                      </thead>
                      <tbody>
                        {blindedSessions.map((b) => (
                          <tr key={b.session_id}>
                            <td><strong>{b.blind_code}</strong></td>
                            <td>{b.topic_title}</td>
                            <td>{b.human_rating_count}</td>
                            <td>
                              <button className="btn secondary" onClick={() => setSelectedBlind(b)}>
                                Rate
                              </button>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  )}
                </div>

                <div>
                  {selectedBlind ? (
                    <form onSubmit={handleHumanRating}>
                      <h3>Reviewing {selectedBlind.blind_code}: {selectedBlind.topic_title}</h3>
                      {selectedBlind.video_filename && (
                        <video
                          controls
                          src={`${API}/api/videos/${selectedBlind.session_id}?token=${encodeURIComponent(token)}`}
                          style={{ width: "100%", maxHeight: 220, borderRadius: 8, marginBottom: 10, background: "#000" }}
                        />
                      )}
                      <div style={{ marginBottom: 10 }}>
                        <label>Reviewer Name</label>
                        <input value={raterName} onChange={(e) => setRaterName(e.target.value)} required />
                      </div>
                      <div className="grid-2" style={{ gap: 8, marginBottom: 10 }}>
                        {BARS_DIMS.map((dim) => (
                          <div className="slider-field" key={dim}>
                            <div className="slider-head">
                              <span>{dim}</span>
                              <span className="badge">{(humanScores[dim] ?? 3.5).toFixed(1)}</span>
                            </div>
                            <input
                              type="range"
                              step="0.1"
                              min="1"
                              max="5"
                              value={humanScores[dim]}
                              onChange={(e) =>
                                setHumanScores({ ...humanScores, [dim]: parseFloat(e.target.value) || 3.0 })
                              }
                            />
                          </div>
                        ))}
                      </div>
                      <div style={{ marginBottom: 10 }}>
                        <label>Reviewer Notes (Optional)</label>
                        <textarea rows="2" value={raterNotes} onChange={(e) => setRaterNotes(e.target.value)} />
                      </div>
                      <button className="btn" type="submit">Submit Expert Rating</button>
                    </form>
                  ) : (
                    <p style={{ color: "#64748b" }}>Click &quot;Rate&quot; next to a recording to begin.</p>
                  )}
                </div>
              </div>
            </div>

            {user.role === "researcher" && (
              <div className="card">
                <h2>Human–AI Agreement Metrics</h2>
                {agreement && Object.keys(agreement.dimensions || {}).length > 0 ? (
                  <div className="table-wrap">
                    <table>
                      <thead>
                        <tr>
                          <th>Dimension</th>
                          <th>Pairs</th>
                          <th>MAE</th>
                          <th>RMSE</th>
                          <th>R²</th>
                          <th>Spearman ρ</th>
                          <th>ICC(2,1)</th>
                          <th>Bland–Altman Bias (95% LoA)</th>
                        </tr>
                      </thead>
                      <tbody>
                        {Object.entries(agreement.dimensions).map(([dim, m]) => (
                          <tr key={dim}>
                            <td><strong>{dim}</strong></td>
                            <td>{m.n_pairs}</td>
                            <td>{m.mae}</td>
                            <td>{m.rmse}</td>
                            <td>{m.r2 ?? "—"}</td>
                            <td>{m.spearman_rho ?? "—"}</td>
                            <td>{m.icc_2_1 ?? "—"}</td>
                            <td>
                              {m.bland_altman_bias} [{m.bland_altman_loa_lower}, {m.bland_altman_loa_upper}]
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                ) : (
                  <p style={{ color: "#64748b" }}>{agreement?.note || "No expert ratings submitted yet."}</p>
                )}
              </div>
            )}
          </>
        )}

        {/* TAB 3: STUDY ANALYTICS (RESEARCHER ONLY) */}
        {tab === "study" && user.role === "researcher" && (
          <>
            {orgOverview && (
              <div className="card">
                <div className="org-hub-header">
                  <div>
                    <h2 style={{ marginBottom: 4 }}>Organization Study Hub &mdash; {orgOverview.organization?.name}</h2>
                    <p style={{ margin: 0, fontSize: "0.86rem", color: "#475569" }}>
                      Share this code with students. New signups are automatically balanced across the 3 study groups.
                    </p>
                  </div>
                  <div className="join-code-box">
                    <div>
                      <div style={{ fontSize: "0.7rem", fontWeight: 700, color: "#1e40af", textTransform: "uppercase" }}>
                        Student Join Code
                      </div>
                      <div className="join-code-text">{orgOverview.organization?.join_code}</div>
                    </div>
                    <button
                      type="button"
                      className="btn secondary"
                      style={{ padding: "6px 12px", fontSize: "0.8rem" }}
                      onClick={() => handleCopyJoinCode(orgOverview.organization?.join_code)}
                    >
                      {copiedCode ? "Copied!" : "Copy Code"}
                    </button>
                  </div>
                </div>

                <div className="group-explainer-grid">
                  <div className="group-explainer-card">
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 6 }}>
                      <strong>Full Coaching</strong>
                      <span className="badge ok">{orgOverview.group_counts?.full_speaksmart ?? 0} enrolled</span>
                    </div>
                    <p style={{ margin: 0, fontSize: "0.82rem", color: "#475569", lineHeight: 1.45 }}>
                      7 skill scores, personalized plain-English AI feedback, and Gemini GROW coaching plan.
                    </p>
                  </div>
                  <div className="group-explainer-card">
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 6 }}>
                      <strong>General Guide</strong>
                      <span className="badge">{orgOverview.group_counts?.generic_control ?? 0} enrolled</span>
                    </div>
                    <p style={{ margin: 0, fontSize: "0.82rem", color: "#475569", lineHeight: 1.45 }}>
                      7 skill scores and a standard presentation checklist without personalized AI coaching.
                    </p>
                  </div>
                  <div className="group-explainer-card">
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 6 }}>
                      <strong>Waitlist</strong>
                      <span className="badge warn">{orgOverview.group_counts?.waitlist ?? 0} enrolled</span>
                    </div>
                    <p style={{ margin: 0, fontSize: "0.82rem", color: "#475569", lineHeight: 1.45 }}>
                      Records pre-test &amp; post-test videos only; full AI coaching unlocks after the study.
                    </p>
                  </div>
                </div>

                <h3>Enrolled Participants Roster</h3>
                {orgOverview.roster && orgOverview.roster.length > 0 ? (
                  <div className="table-wrap">
                    <table>
                      <thead>
                        <tr>
                          <th>Name</th>
                          <th>Username</th>
                          <th>Assigned Group</th>
                          <th>Sessions Completed</th>
                          <th>Status</th>
                        </tr>
                      </thead>
                      <tbody>
                        {orgOverview.roster.map((stu) => (
                          <tr key={stu.user_id}>
                            <td><strong>{stu.full_name}</strong></td>
                            <td>{stu.username}</td>
                            <td>
                              <span className="badge">{GROUP_LABELS[stu.study_group] || stu.study_group}</span>
                            </td>
                            <td>{stu.completed_sessions}</td>
                            <td>
                              <span className={`badge ${stu.status === "withdrawn" ? "err" : "ok"}`}>
                                {stu.status}
                              </span>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                ) : (
                  <p style={{ color: "#64748b", margin: 0 }}>
                    No organization students enrolled yet. Share join code <code>{orgOverview.organization?.join_code}</code>.
                  </p>
                )}
              </div>
            )}

            <div className="card">
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 12, flexWrap: "wrap", marginBottom: 14 }}>
                <h2 style={{ margin: 0 }}>Pilot Study Summary</h2>
                <button type="button" className="btn secondary" onClick={handleExportStudyData}>
                  Export Study Data (JSON)
                </button>
              </div>
              {ittSummary && (
                <>
                  <div className="delivery-strip" style={{ marginBottom: 16 }}>
                    <div className="delivery-stat">
                      <div className="delivery-stat-label">Enrolled</div>
                      <div className="delivery-stat-val">{ittSummary.total_randomized_participants ?? 0}</div>
                    </div>
                    <div className="delivery-stat">
                      <div className="delivery-stat-label">Completed</div>
                      <div className="delivery-stat-val">{ittSummary.total_completed_sessions ?? 0}</div>
                    </div>
                    <div className="delivery-stat">
                      <div className="delivery-stat-label">Failed Validations</div>
                      <div className="delivery-stat-val">{ittSummary.total_failed_validations ?? 0}</div>
                    </div>
                    <div className="delivery-stat">
                      <div className="delivery-stat-label">Attrition Rate</div>
                      <div className="delivery-stat-val">{ittSummary.attrition_rate ?? 0}%</div>
                    </div>
                  </div>
                  <div className="table-wrap">
                    <table>
                      <thead>
                        <tr>
                          <th>Study Group</th>
                          <th>Enrolled</th>
                          <th>Withdrawn</th>
                          <th>Completed</th>
                          <th>Failed</th>
                          <th>Pre-test</th>
                          <th>Post-test</th>
                          <th>Gain</th>
                          <th>Practiced</th>
                          <th>Unfamiliar</th>
                        </tr>
                      </thead>
                      <tbody>
                        {Object.entries(ittSummary.groups || {}).map(([g, stats]) => (
                          <tr key={g}>
                            <td><strong>{GROUP_LABELS[g] || g}</strong></td>
                            <td>{stats.enrolled}</td>
                            <td>{stats.withdrawn}</td>
                            <td>{stats.completed_sessions}</td>
                            <td>{stats.failed_sessions}</td>
                            <td>{stats.pretest_mean ?? "—"}</td>
                            <td>{stats.posttest_mean ?? "—"}</td>
                            <td>{stats.pre_to_post_gain ?? "—"}</td>
                            <td>{stats.practiced_post_mean ?? "—"}</td>
                            <td>{stats.unfamiliar_post_mean ?? "—"}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </>
              )}
            </div>

            <div className="card">
              <h2>AI-vs-Human Validation</h2>
              {agreement && Object.keys(agreement.dimensions || {}).length > 0 ? (
                <div className="table-wrap">
                  <table>
                    <thead>
                      <tr>
                        <th>Dimension</th>
                        <th>Pairs</th>
                        <th>MAE</th>
                        <th>RMSE</th>
                        <th>R²</th>
                        <th>Spearman ρ</th>
                        <th>ICC(2,1)</th>
                        <th>Bland–Altman Bias (95% LoA)</th>
                      </tr>
                    </thead>
                    <tbody>
                      {Object.entries(agreement.dimensions).map(([dim, m]) => (
                        <tr key={dim}>
                          <td><strong>{dim}</strong></td>
                          <td>{m.n_pairs}</td>
                          <td>{m.mae}</td>
                          <td>{m.rmse}</td>
                          <td>{m.r2 ?? "—"}</td>
                          <td>{m.spearman_rho ?? "—"}</td>
                          <td>{m.icc_2_1 ?? "—"}</td>
                          <td>
                            {m.bland_altman_bias} [{m.bland_altman_loa_lower}, {m.bland_altman_loa_upper}]
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              ) : (
                <p style={{ color: "#64748b", margin: 0 }}>{agreement?.note || "No expert ratings submitted yet."}</p>
              )}
            </div>

            <div className="card">
              <h3>Baseline-Adjusted Group Comparison (ANCOVA)</h3>
              {ittSummary?.ancova?.available ? (
                <p>
                  Paired ITT participants: <strong>{ittSummary.ancova.paired_participants}</strong> &bull; Group F-stat:{" "}
                  <strong>{ittSummary.ancova.group_f_stat}</strong> &bull; p-value:{" "}
                  <strong>{ittSummary.ancova.group_p_value}</strong> &bull; Model R²:{" "}
                  <strong>{ittSummary.ancova.r_squared}</strong>
                </p>
              ) : (
                <p style={{ color: "#64748b" }}>{ittSummary?.ancova?.message}</p>
              )}
            </div>

            <div className="card">
              <h3>Participant Registry</h3>
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>ID</th>
                      <th>Name</th>
                      <th>Study Group</th>
                      <th>Status</th>
                      <th>Reason / Action</th>
                    </tr>
                  </thead>
                  <tbody>
                    {participants.map((p) => (
                      <tr key={p.participant_id}>
                        <td><strong>{p.participant_id}</strong></td>
                        <td>{p.display_name}</td>
                        <td>{GROUP_LABELS[p.study_group] || p.study_group}</td>
                        <td>
                          <span className={`badge ${p.status === "withdrawn" ? "err" : "ok"}`}>
                            {p.status}
                          </span>
                        </td>
                        <td>
                          {p.status === "withdrawn" ? (
                            <span>{p.withdrawal_reason || "Withdrawn"}</span>
                          ) : (
                            <button className="btn secondary" onClick={() => markWithdrawn(p)}>
                              Log Withdrawal
                            </button>
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </>
        )}

        {/* TAB 4: HISTORY */}
        {tab === "history" && user.role !== "evaluator" && (
          <div className="card">
            <h2>{user.role === "researcher" ? "All Logged Presentations" : "My Presentation History"}</h2>
            {sessions.length === 0 ? (
              <p style={{ color: "#64748b", margin: 0 }}>
                No presentations logged yet. Analyze or record a presentation in the Analyze tab to see your history.
              </p>
            ) : (
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Date</th>
                      <th>Participant</th>
                      <th>Group</th>
                      <th>Phase / Topic</th>
                      <th>Status</th>
                      <th>Overall</th>
                      <th></th>
                    </tr>
                  </thead>
                  <tbody>
                    {sessions.map((s) => (
                      <tr key={s.session_id}>
                        <td>{new Date(s.created_at).toLocaleString()}</td>
                        <td>{s.participant_id}</td>
                        <td>{GROUP_LABELS[s.study_group] || s.study_group}</td>
                        <td>{s.session_phase} / {s.topic_type} – {s.topic_title}</td>
                        <td>
                          <span className={`badge ${s.status === "completed" ? "ok" : "err"}`}>
                            {s.status}
                          </span>
                        </td>
                        <td><strong>{s.scores?.["Overall Rating"] ?? "—"}</strong></td>
                        <td>
                          {s.status === "completed" && (
                            <button
                              className="btn secondary"
                              onClick={() => {
                                setResult({
                                  ...s,
                                  scores_hidden_for_trial: s.study_group === "waitlist",
                                  visible_scores: s.study_group === "waitlist" ? {} : s.scores,
                                  visible_shap: s.study_group === "full_speaksmart" ? s.shap_explanations : {},
                                  visible_modalities:
                                    s.study_group === "full_speaksmart" ? s.modality_contributions : {},
                                });
                                setTab("analyze");
                              }}
                            >
                              View
                            </button>
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        )}
      </main>
    </div>
  );
}
