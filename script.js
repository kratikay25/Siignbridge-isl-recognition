const signLabel = document.getElementById("signLabel");
const confidenceBar = document.getElementById("confidenceBar");
const confidenceText = document.getElementById("confidenceText");
const confirmedSign = document.getElementById("confirmedSign");
const speakBtn = document.getElementById("speakBtn");
const audioPlayer = document.getElementById("audioPlayer");

let lastStableSign = null;

async function pollPrediction() {
  try {
    const res = await fetch("/api/prediction");
    const data = await res.json();

    signLabel.textContent = data.sign || "—";
    const pct = Math.round((data.confidence || 0) * 100);
    confidenceBar.style.width = pct + "%";
    confidenceText.textContent = `Confidence: ${pct}%`;

    if (data.stable_sign) {
      confirmedSign.textContent = data.stable_sign;
      speakBtn.disabled = false;
      lastStableSign = data.stable_sign;
    } else {
      confirmedSign.textContent = "Waiting for a stable sign…";
      speakBtn.disabled = true;
    }
  } catch (err) {
    console.error("Prediction poll failed:", err);
  }
}

speakBtn.addEventListener("click", async () => {
  if (!lastStableSign) return;
  speakBtn.disabled = true;
  speakBtn.textContent = "Generating speech…";
  try {
    const res = await fetch("/api/speak", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: lastStableSign }),
    });
    if (!res.ok) throw new Error("Speech generation failed");
    const blob = await res.blob();
    const url = URL.createObjectURL(blob);
    audioPlayer.src = url;
    audioPlayer.style.display = "block";
    audioPlayer.play();

    // reset the stable sign server-side so the next confirmation is fresh
    await fetch("/api/reset_stable", { method: "POST" });
  } catch (err) {
    console.error(err);
    alert("Could not generate speech. Is the server running?");
  } finally {
    speakBtn.textContent = "🔊 Speak Confirmed Sign";
    speakBtn.disabled = false;
  }
});

setInterval(pollPrediction, 400);
pollPrediction();
