# ASL to Arabic

Recognises **American Sign Language (ASL)** from a webcam (MediaPipe hand landmarks)
and shows the meaning in **English and Arabic**.

> This repo has the ASL part only. Do NOT run anything outside the `asl/` folder.

## 1. Install (once)

Python 3.10 or 3.11 recommended.

```
pip install -r requirements.txt
pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
```

## 2. Try it (run from this folder)

**Words test page** - uses the Transformer model, 78% on a person it never saw
(pick a sign, press Test, do the sign, see the top 3 answers):
```
python asl\tools\asl_test_web.py
```
Or just double-click **`try_asl_words.bat`**. Then open http://127.0.0.1:5001 and choose your laptop camera.

**Spelling with letters (A-Z):**
```
python asl\tools\spell_live.py
```
Or double-click **`try_asl_spelling.bat`**.
Hold each letter still for about half a second. Lower your hand between two same letters.

## 3. Use a Raspberry Pi camera instead of the laptop camera

Copy `pi_camera_server.py` to the Raspberry Pi, install the camera dependencies, and start the stream:

```
scp pi_camera_server.py pi@PI_IP:~/pi_camera_server.py
sudo apt update
sudo apt install python3-opencv python3-picamera2
python3 ~/pi_camera_server.py --token YOUR_TOKEN
```

Find the Pi IP address with `hostname -I`, then run this from the project folder in Windows PowerShell. Paste the URL when prompted:

```
.\try_asl_pi.bat
```

Or start the server directly:

```
python asl\server\asl_server.py --stream "http://PI_IP:8000/stream.mjpg?token=YOUR_TOKEN"
```

The existing MediaPipe test page opens at `http://127.0.0.1:5002`. Its Camera selector lets you switch between the Raspberry Pi camera and the laptop camera; selecting the laptop camera may prompt for browser camera permission. The same Words/Letters controls, MediaPipe finder setting, and results remain on this page.

## 4. Tips for good results
- Sit about one arm's length from the camera, upper body and both hands visible.
- Good light in front of you (not a window behind you).
- Watch the example video for each sign in `static/asl_ref/` and copy it.
- The model knows only these 14 words:
  stop, enough, ok, hello, no, help, medicine, sorry, hospital, where, need, hungry, I, me.
  Any other sign will be "detected" as the closest of these 14.

## 5. Folders
- `asl/pipeline/`  training steps (step0 ... step7)
- `asl/alphabet/`  letter model
- `asl/tools/`     live test page and spelling tool
- `asl/models/`    trained models
