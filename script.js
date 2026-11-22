async function updatePrediction() {
  try {
    let res = await fetch("/predict");
    let data = await res.json();

    let numberEl = document.getElementById("numberVal");
    let badge = document.getElementById("badge");

    numberEl.innerText = data.number;

    if (data.number === "No Hand") {
      badge.innerText = "NO HAND DETECTED";
      badge.className = "no-hand";
    } else {
      badge.innerText = "SIGN DETECTED";
      badge.className = "detected";
    }

  } catch (e) {
    console.log("error:", e);
  }
}

setInterval(updatePrediction, 300);