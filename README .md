# 🎨 PixelWave – AI-Powered Virtual Drawing System

**Your Hands. Your Imagination. Your Canvas.**

PixelWave lets you draw in the air. Using only your laptop webcam and your hand, you can draw, change colours, erase and save your artwork, with no mouse and no touchscreen. Hand gestures are recognised by a **custom machine-learning model trained on my own collected data**.

> 📹 **Demo:** _add a GIF or video link here_ (e.g. `demo/pixelwave_demo.gif`)

---

## ✨ Features

- ✋ **Real-time hand tracking** with MediaPipe (21 hand landmarks)
- 🧠 **Custom gesture classifier** (trained on my own data) that recognises 4 gestures
- 🖊️ **Draw** on a virtual canvas with your index finger
- 🎨 **Multiple colours** chosen from an on-screen toolbar
- 🧽 **Two erasers:** a toolbar eraser and an open-palm eraser
- 🗑️ **Clear canvas** button
- 💾 **Save artwork** as a PNG on a clean white background
- 🌊 **Line smoothing** and **gesture voting** for stable, shake-free drawing

---

## 🖐️ Gestures

| Gesture | Name | Action |
|---|---|---|
| ☝️ Index finger up | `draw` | Draw on the canvas |
| ✌️ Index + middle finger up | `select` | Pick a colour / eraser / clear from the toolbar |
| 🖐️ Open palm | `erase` | Erase under your palm |
| ✊ Fist | `idle` | Do nothing (rest your hand) |

**Keyboard:** `s` = save artwork, `q` = quit

---

## 🛠️ Tech Stack

| Tool | Purpose |
|---|---|
| Python 3.11 | Programming language |
| OpenCV | Webcam access, drawing, display |
| MediaPipe 0.10.21 | Hand landmark detection |
| NumPy 1.26.4 | Canvas and landmark maths |
| scikit-learn | Training the gesture classifier |
| pandas | Loading and handling the dataset |
| matplotlib | Confusion matrix plot |
| joblib | Saving / loading the trained model |

---

## 🧠 How It Works

```
Webcam frame
    │
    ▼
MediaPipe Hand Landmarker  →  21 hand landmarks (x, y)
    │
    ▼
Normalisation  →  42 numbers describing only the hand SHAPE
    │
    ▼
Trained gesture classifier  →  draw / select / erase / idle
    │
    ▼
Majority vote over last 5 frames  →  stable gesture
    │
    ▼
Action: draw line / pick toolbar button / erase / nothing
    │
    ▼
Canvas + webcam + toolbar combined and displayed
```

### The machine learning part

1. **Data collection** (`collect_data.py`): I recorded landmark data for each gesture from the webcam, about 420 samples per gesture, in a balanced dataset.
2. **Normalisation** (`gesture_utils.py`): landmarks are shifted so the wrist is at (0, 0) and divided by the hand size (wrist to middle-finger base). The model therefore learns the *shape* of the hand, not where it is on screen or how far it is from the camera.
3. **Training** (`train_model.py`): three algorithms were compared on an 80/20 train-test split:
   - Random Forest
   - K-Nearest Neighbours
   - Support Vector Machine

   The best model is saved to `models/gesture_model.pkl`.
4. **Result:** best test accuracy of **99.41%** (first version of the dataset).
5. **Live inference** (`pixelwave_ml.py`): the model predicts the gesture every frame.

> ⚠️ **Note on accuracy:** consecutive webcam frames look very similar, so the random test split contains near-copies of training samples and the score is optimistic. Live testing in different conditions is the real check, and the model is improved by collecting more varied data (see *Retraining*).

---

## 📁 Project Structure

```
PixelWave/
├── models/
│   ├── hand_landmarker.task      # MediaPipe hand model
│   └── gesture_model.pkl         # My trained gesture classifier
├── data/
│   ├── gesture_data.csv          # Collected landmark dataset
│   └── confusion_matrix.png      # Model evaluation plot
├── saved_art/                    # Saved drawings appear here
│
├── pixelwave_ml.py               # ⭐ Main app (ML-powered)
├── pixelwave_final.py            # Rule-based version (baseline)
├── gesture_utils.py              # Shared detector + normalisation code
├── collect_data.py               # Record gesture training data
├── train_model.py                # Train and save the classifier
└── README.md
```

---

## 🚀 Installation

### 1. Clone the project

```bash
git clone <your-repo-url>
cd PixelWave
```

### 2. Create the environment

```bash
conda create -n pixelwave python=3.11
conda activate pixelwave
```

### 3. Install the libraries

```bash
pip install opencv-python numpy==1.26.4 mediapipe==0.10.21
pip install scikit-learn pandas matplotlib joblib
```

> The NumPy and MediaPipe versions above are pinned because newer NumPy versions caused compatibility problems with MediaPipe.

### 4. Download the hand model

Download `hand_landmarker.task` from the MediaPipe models page and place it in the `models/` folder:

```
https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
```

---

## ▶️ Usage

### Run the app

```bash
python pixelwave_ml.py
```

Sit about an arm's length from the camera with good, even lighting and keep your whole hand in view.

### Train your own gesture model

If `models/gesture_model.pkl` is missing, or you want to improve it:

```bash
python collect_data.py     # hold keys 1-4 to record each gesture
python train_model.py      # trains, compares models, saves the best one
```

| Key | Gesture recorded |
|---|---|
| 1 | draw |
| 2 | select |
| 3 | erase |
| 4 | idle |

---

## 🔁 Retraining and Improving the Model

The model improves with more **varied** data, not by training again on the same data. To improve it:

1. Run `collect_data.py` and add samples in new conditions: other hand, different distance, angle, lighting and screen position.
2. Keep the four gestures roughly balanced.
3. Run `train_model.py` again.
4. Test live with `pixelwave_ml.py`.

### Version log

| Version | Data | Best model | Test accuracy | Notes |
|---|---|---|---|---|
| v1 | ~420 samples per gesture | _fill in_ | 99.41% | First dataset |
| v2 | _fill in_ | _fill in_ | _fill in_ | _what you added / what improved_ |

---

## 🧩 Challenges and Solutions

| Challenge | Solution |
|---|---|
| NumPy and MediaPipe version conflict | Pinned NumPy 1.26.4 and MediaPipe 0.10.21 in a dedicated Conda environment |
| Shaky lines from jittery landmark detection | Added exponential smoothing of the fingertip position |
| A stray line across the screen when the hand re-enters the frame | Reset the previous point whenever the hand disappears or the gesture changes |
| Hand-written finger rules were limited | Replaced them with a trained gesture classifier, which added a new palm-eraser gesture |
| Gesture predictions flickering between frames | Majority vote over the last 5 predictions |
| Model depended on hand position and distance | Normalised landmarks relative to the wrist and hand size |

---

## 🔮 Future Improvements

- Undo / redo
- Brush size control with a pinch gesture
- Shape recognition (rough circle → perfect circle)
- More gestures and colours
- Recording the drawing session as a video
- Two-hand support
- A small tracking-free calibration step for new users

---

## 🙏 Acknowledgements

- [MediaPipe](https://developers.google.com/mediapipe) for the hand landmark model
- OpenCV, NumPy and scikit-learn communities

---

## 👤 Author

**_Your Name_**
_Add your GitHub / LinkedIn link here_

---

## 📄 License

_Add a license (for example MIT) before publishing._
