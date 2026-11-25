"""ASL test page - try signs in the browser and see the model's accuracy.
Completely separate from app.py (Egyptian Sign Language is not touched).

    python asl\\tools\\asl_test_web.py
    then open  http://127.0.0.1:5001

Pick the sign you will do -> press "Test" -> 3-2-1 -> do the sign (2.5 s) -> the model answers (top 3).
The page keeps a score per sign so you can see the accuracy. Nothing is saved on disk
(the clip is deleted right after the prediction). Only this computer can open the page.
"""
import os, sys, tempfile, csv
import cv2, numpy as np, joblib
import mediapipe as mp
from flask import Flask, request, jsonify
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "pipeline"))
import config as C
from asl_features import clip_features

from asl_features import PER_HAND
# Default = the best model: the Transformer (78% on a person it never saw).
# Old Random Forest (62%):  set ASL_MODEL=asl\models\rf\asl_round2_rf_holdout.pkl
TR_PATH = os.path.join(C.MODELS, "transformer", "asl_transformer_holdout.pt")
MODEL = os.environ.get("ASL_MODEL") or (TR_PATH if os.path.exists(TR_PATH) else os.path.join(C.MODELS, "rf", "asl_round2_rf_holdout.pkl"))
IS_TR = MODEL.endswith(".pt")
if IS_TR:
    import torch, torch.nn as nn
    torch.set_num_threads(1)
    class LandmarkTransformer(nn.Module):           # same as asl/pipeline/step7_train_transformer.py
        def __init__(self, n_in, n_cls, steps, d=96, heads=4, layers=3, ff=192, drop=0.2):
            super().__init__()
            self.emb = nn.Sequential(nn.Linear(n_in, d), nn.GELU(), nn.Dropout(drop), nn.Linear(d, d))
            self.cls = nn.Parameter(torch.zeros(1, 1, d))
            self.pos = nn.Parameter(torch.randn(1, steps + 1, d) * 0.02)
            enc = nn.TransformerEncoderLayer(d, heads, ff, drop, activation="gelu", batch_first=True, norm_first=True)
            self.enc = nn.TransformerEncoder(enc, layers)
            self.norm = nn.LayerNorm(d)
            self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(d, n_cls))
        def forward(self, x):
            h = self.emb(x)
            h = torch.cat([self.cls.expand(len(h), -1, -1), h], 1) + self.pos[:, :h.shape[1] + 1]
            return self.head(self.norm(self.enc(h)[:, 0]))
    CK = torch.load(MODEL, map_location="cpu", weights_only=False)
    LABELS, TSTEPS = list(CK["labels"]), CK["time_steps"]
    NET = LandmarkTransformer(CK["n_in"], len(LABELS), TSTEPS, **CK["arch"]); NET.load_state_dict(CK["state_dict"]); NET.eval()
    MU, SD = CK["mean"], CK["std"]
    def predict_proba(L, P):
        v = clip_features(L, P, TSTEPS)
        if v is None: return None
        a = v[:TSTEPS * 2 * PER_HAND].reshape(TSTEPS, 2 * PER_HAND); b = v[TSTEPS * 2 * PER_HAND:].reshape(TSTEPS, 4)
        x = (np.concatenate([a, b], 1) - MU) / SD
        with torch.no_grad():
            return torch.softmax(NET(torch.tensor(x[None], dtype=torch.float32)), 1)[0].numpy()
else:
    B = joblib.load(MODEL)
    LABELS, CLF = B["labels"], B["classifier"]
    def predict_proba(L, P):
        v = clip_features(L, P, B["t_steps"])
        if v is None: return None
        p = CLF.predict_proba(v[None])[0]; out = np.zeros(len(LABELS))
        out[CLF.classes_] = p; return out
VOC = {r["gloss"]: r for r in csv.DictReader(open(C.VOCAB_CSV, encoding="utf-8-sig"))}
AR = lambda g: VOC.get(g, {}).get("arabic", "")
hands = mp.solutions.hands.Hands(static_image_mode=False, max_num_hands=2, model_complexity=C.MP_MODEL_COMPLEXITY,
                                 min_detection_confidence=C.MP_MIN_DETECTION, min_tracking_confidence=0.5)
# only the words recorded by our friends (round 2 + 3); other WLASL-only words are hidden
SHOW = [g for g in C.ROUND2_SIGNS if g in LABELS and g not in getattr(C, "REMOVED_SIGNS", set())]
KEEP = np.array([1.0 if g in SHOW else 0.0 for g in LABELS])
app = Flask(__name__)

def landmarks(path):
    cap = cv2.VideoCapture(path); LM, PR = [], []
    while True:
        ok, fr = cap.read()
        if not ok: break
        if C.FLIP_LIKE_APP: fr = cv2.flip(fr, 1)
        res = hands.process(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
        lm = np.zeros((2, 21, 3), np.float32); pr = np.zeros(2, np.float32)
        if res.multi_hand_landmarks:
            for hl, hd in zip(res.multi_hand_landmarks, res.multi_handedness):
                s = 0 if hd.classification[0].label == "Right" else 1
                if pr[s]:
                    s = 1 - s
                    if pr[s]: continue
                lm[s] = [(p.x, p.y, p.z) for p in hl.landmark]; pr[s] = 1
        LM.append(lm); PR.append(pr)
    cap.release()
    return (np.array(LM), np.array(PR)) if LM else (None, None)

@app.post("/predict")
def predict():
    f = request.files["clip"]; fd, path = tempfile.mkstemp(suffix=".webm"); os.close(fd)
    try:
        f.save(path); L, P = landmarks(path)
    finally:
        os.remove(path)
    if L is None: return jsonify(error="could not read the video")
    seen = float(P.max(1).mean())
    p = predict_proba(L, P)
    if p is None or P.max(1).sum() < C.MIN_HAND_FRAMES:
        return jsonify(error="no hands seen - show both hands to the camera", hand_rate=seen)
    p = p * KEEP; p = p / max(p.sum(), 1e-9)          # answer only with the words our friends recorded
    top = np.argsort(-p)[:3]
    return jsonify(top=[dict(sign=LABELS[j], arabic=AR(LABELS[j]), p=round(float(p[j]), 3)) for j in top],
                   hand_rate=round(seen, 2), frames=len(P))

@app.get("/")
def page():
    opts = "".join(f'<option value="{g}">{g} – {AR(g)}</option>' for g in SHOW)
    return PAGE.replace("{{OPTS}}", opts).replace("{{MODEL}}", os.path.basename(MODEL)).replace("{{N}}", str(len(SHOW)))

PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>ASL test</title>
<style>body{font-family:Segoe UI,Tahoma,sans-serif;background:#111827;color:#e5e7eb;margin:0;padding:16px}
.wrap{display:flex;gap:18px;flex-wrap:wrap}.card{background:#1f2937;border-radius:12px;padding:14px}
video{width:560px;max-width:100%;border-radius:10px;transform:scaleX(-1);background:#000}
button{font-size:18px;padding:10px 22px;border:0;border-radius:8px;background:#2563eb;color:#fff;cursor:pointer}
button:disabled{background:#4b5563}select{font-size:17px;padding:8px;border-radius:8px}
#count{position:absolute;top:40%;left:0;right:0;text-align:center;font-size:90px;font-weight:700;color:#fbbf24;text-shadow:0 0 12px #000}
.res{font-size:28px;margin:6px 0}.ok{color:#34d399}.bad{color:#f87171}.small{color:#9ca3af;font-size:14px}
table{border-collapse:collapse;width:100%}td,th{padding:4px 8px;border-bottom:1px solid #374151;text-align:left}</style></head><body>
<h2>ASL test – model: {{MODEL}} ({{N}} signs)</h2>
<div class="wrap"><div class="card" style="position:relative">
 <video id="v" autoplay muted playsinline></video><div id="count"></div>
 <p>Camera: <select id="cam" onchange="startCam(this.value)"></select></p>
 <p>Sign to test: <select id="sign">{{OPTS}}</select>
 <button id="go" onclick="test()">● Test (3-2-1, 2.5 s)</button></p>
 <p class="small">Start with hands down, do the sign once, hands down again. About 1 m from the camera, both hands visible.</p>
</div><div class="card" style="min-width:330px">
 <div id="out" class="res">Press Test</div><div id="top3" class="small"></div>
 <h3>Score</h3><div id="total" class="res">–</div>
 <table id="tab"><tr><th>sign</th><th>correct</th><th>tries</th><th>%</th></tr></table>
 <p><button onclick="score={};render()" style="font-size:14px;padding:6px 12px;background:#374151">reset score</button></p>
</div></div>
<script>
let stream, score={};
async function startCam(id){
  if(stream) stream.getTracks().forEach(t=>t.stop());
  stream=await navigator.mediaDevices.getUserMedia({video:id?{deviceId:{exact:id},width:640,height:480}:{width:640,height:480},audio:false});
  v.srcObject=stream;
}
(async()=>{
  await startCam();                                   // ask permission once so camera names are visible
  const cams=(await navigator.mediaDevices.enumerateDevices()).filter(d=>d.kind==="videoinput");
  cam.innerHTML=cams.map(c=>`<option value="${c.deviceId}">${c.label||"camera"}</option>`).join("");
  const real=cams.find(c=>!/droidcam|obs|virtual/i.test(c.label));   // prefer the laptop webcam
  if(real){cam.value=real.deviceId; await startCam(real.deviceId)}
})();
const sleep=ms=>new Promise(r=>setTimeout(r,ms));
async function test(){
  go.disabled=true; out.textContent="..."; top3.textContent="";
  for(const n of [3,2,1]){count.textContent=n; await sleep(1000)} count.textContent="●";
  const mime=MediaRecorder.isTypeSupported("video/webm;codecs=vp8")?"video/webm;codecs=vp8":"video/webm";
  const rec=new MediaRecorder(stream,{mimeType:mime}), ch=[]; rec.ondataavailable=e=>ch.push(e.data);
  const done=new Promise(r=>rec.onstop=r); rec.start(); await sleep(2500); rec.stop(); await done; count.textContent="";
  out.textContent="thinking..."; const fd=new FormData(); fd.append("clip",new Blob(ch,{type:"video/webm"}),"c.webm");
  const r=await (await fetch("/predict",{method:"POST",body:fd})).json(); go.disabled=false;
  if(r.error){out.innerHTML=`<span class="bad">${r.error}</span>`; return}
  const want=sign.value, got=r.top[0].sign, ok=got===want;
  out.innerHTML=`<span class="${ok?'ok':'bad'}">${ok?'✔':'✘'} ${got} ${r.top[0].arabic} (${Math.round(r.top[0].p*100)}%)</span>`;
  top3.textContent="top 3: "+r.top.map(t=>`${t.sign} ${Math.round(t.p*100)}%`).join(" | ")+`   · hands seen in ${Math.round(r.hand_rate*100)}% of frames`;
  score[want]=score[want]||[0,0,0]; score[want][0]+=ok; score[want][1]+=1; score[want][2]+=r.top.some(t=>t.sign===want); render();
}
function render(){
  let c=0,n=0,t3=0; tab.innerHTML="<tr><th>sign</th><th>correct</th><th>tries</th><th>%</th></tr>";
  for(const [k,[a,b,d]] of Object.entries(score)){c+=a;n+=b;t3+=d; tab.innerHTML+=`<tr><td>${k}</td><td>${a}</td><td>${b}</td><td>${Math.round(100*a/b)}%</td></tr>`}
  total.textContent=n?`${c}/${n} correct = ${Math.round(100*c/n)}%  (top-3 ${Math.round(100*t3/n)}%)`:"–";
}
</script></body></html>"""

if __name__ == "__main__":
    print("Open http://127.0.0.1:5001   (Ctrl+C to stop)")
    app.run(host="127.0.0.1", port=5001, debug=False, threaded=False)
