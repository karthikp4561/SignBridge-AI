const API_BASE = "http://127.0.0.1:8000";

export async function checkHealth() {
  const res = await fetch(`${API_BASE}/health`);
  if (!res.ok) throw new Error("Backend offline");
  return res.json();
}

export async function fetchSigns() {
  const res = await fetch(`${API_BASE}/api/signs`);
  if (!res.ok) throw new Error("Failed to load signs");
  return res.json();
}

export async function textToSign(text, includeLandmarks = true) {
  const res = await fetch(`${API_BASE}/api/sign/from-text`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text, include_landmarks: includeLandmarks }),
  });
  if (!res.ok) throw new Error("Text-to-sign request failed");
  return res.json();
}

export async function glossesToSentence(glosses, speak = true) {
  const res = await fetch(`${API_BASE}/api/nlp/sentence`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ glosses, speak }),
  });
  if (!res.ok) throw new Error("Gloss-to-sentence request failed");
  return res.json();
}

export async function audioToSign(file, includeLandmarks = true) {
  const formData = new FormData();
  formData.append("file", file);

  const res = await fetch(
    `${API_BASE}/api/sign/from-audio?include_landmarks=${includeLandmarks}`,
    {
      method: "POST",
      body: formData,
    }
  );
  if (!res.ok) throw new Error("Audio-to-sign request failed");
  return res.json();
}

export async function evaluateSignFrames(userId, targetSign, frames) {
  const res = await fetch(`${API_BASE}/api/coach/evaluate-frames`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      user_id: userId,
      target_sign: targetSign,
      frames,
    }),
  });
  if (!res.ok) throw new Error("Evaluation failed");
  return res.json();
} 

export async function fetchUserProgress(userId = 1) {
  const res = await fetch(`${API_BASE}/api/users/${userId}/progress`);
  if (!res.ok) throw new Error("Failed to load user progress");
  return res.json();
}

export async function predictSignFrames(frames) {
  const res = await fetch(`${API_BASE}/api/translate/predict-frames`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ frames }),
  });
  if (!res.ok) throw new Error("Sign prediction failed");
  return res.json();
}

