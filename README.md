# Real-Time Sign Language Detection and Emotion Tracker

A real-time computer vision project that recognizes hand signs and tracks facial emotion from a single webcam. Recognized signs are built into a sentence, and every sign is logged together with the emotion shown at that moment.

## Features

- **Hand tracking:** 21 hand landmarks per frame using MediaPipe HandLandmarker.
- **Sign recognition:** rule-based classifier on finger states. No dataset or model training needed.
- **Emotion tracking:** DeepFace detects seven emotions (happy, sad, angry, surprise, fear, disgust, neutral) in a background thread, so video stays smooth.
- **Stable emotion output:** averaging, neutral boost, minimum confidence and a rolling 10-second emotion panel.
- **Sentence builder:** a sign is added only after it stays steady, and repeats are prevented.
- **Hand-over-face handling:** emotion updates pause and signs are ignored while the hand covers the face.
- **Session log:** `session_log.csv` with time, sign and emotion for each accepted sign.

## Supported Signs

| Fingers (Thumb Index Middle Ring Pinky) | Sign |
|---|---|
| 1 1 1 1 1 | HELLO |
| 0 0 0 0 0 | YES |
| 1 0 0 0 0 | GOOD (thumbs-up) |
| 0 1 1 0 0 | PEACE |
| 1 1 0 0 1 | I LOVE YOU |
| 1 0 0 0 1 | CALL ME |
| 0 1 0 0 0 | ONE / LOOK |
| 0 1 1 1 0 | THREE |
| 0 1 1 1 1 | FOUR |
| 1 1 0 0 0 | L / WAIT |
| 0 0 0 0 1 | ME / SMALL |
| 0 0 1 0 0 | BAD |
| thumb touches index, other 3 up | OK |

## How It Works

1. Read a webcam frame and mirror it.
2. Detect the face (OpenCV Haar cascade).
3. Detect the hand and get 21 landmarks (MediaPipe).
4. Work out which fingers are extended using joint angles and distances, then match the pattern to a sign.
5. Every few frames, send the face crop to the emotion thread (DeepFace).
6. Add a sign to the sentence once it has been steady for 15 frames.
7. Draw the results on screen and save the session log on exit.

## Tech Stack

Python 3.10 or 3.11, OpenCV, MediaPipe, DeepFace (TensorFlow / tf-keras), NumPy.

## Installation
pip install -r requirements.txt
```

`requirements.txt`:

```
opencv-python
mediapipe
deepface
tf-keras
numpy
```

## Usage

```bash
python sign_emotion_tracker.py
```

On the first run, the hand model (about 7 MB) and the face cascade file download automatically, so an internet connection is needed. DeepFace also downloads its emotion weights the first time.

| Key | Action |
|---|---|
| `q` | Quit and save the session log |
| `c` | Clear the sentence |
| `s` | Save a screenshot |

## Output

- Live window with the face box, emotion label, hand skeleton, detected sign, finger states, FPS and sentence bar.
- `session_log.csv` with the columns `time`, `sign`, `emotion_at_that_moment`.
- A whole-session emotion summary printed in the console.

## Screenshots

Add your screenshots to a `screenshots/` folder and link them here:

```
![OK sign](screenshots/output1.jpg)
![CALL ME sign](screenshots/output2.jpg)
![PEACE sign](screenshots/output3.jpg)
```

## Troubleshooting

- **Emotion not loading:** run `pip install tf-keras` and `pip install --upgrade deepface`. The console shows `Emotion model loaded OK` when it works.
- **Crash about an empty cascade (`!empty()`):** OpenCV 5 does not bundle the Haar cascade file. The script downloads it automatically, or you can use `pip install opencv-python==4.10.0.84`.
- **Webcam not found:** close other apps using the camera, or change `VideoCapture(0)` to `VideoCapture(1)`.
- **Python 3.12 or newer:** TensorFlow can cause problems, so use Python 3.10 or 3.11.

## Limitations

- Static hand shapes only, with no motion-based signs.
- Small sign vocabulary, with simplified labels rather than a full sign language.
- One hand is tracked.
- Emotion accuracy drops with glasses, poor light, side views or a covered mouth.
- The thumbs-up rule assumes the thumb points upward.

## Future Work

- Dynamic signs using landmark sequences (LSTM or transformer).
- A trained classifier on an ASL or ISL dataset.
- Two-hand and body pose tracking.
- A more robust face detector.
- Text-to-speech for recognized sentences.
- Accuracy testing on a labeled dataset.
## License

MIT License (add a `LICENSE` file), or choose another license.
