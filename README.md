# ParkinsonsEye

A Parkinson's disease detection tool that uses a wearable accelerometer and a 1D convolutional neural network to analyse hand tremor patterns and estimate the likelihood of Parkinson's disease — in real time.

---

## How it works

1. **Data collection** — an Arduino (Adafruit ItsyBitsy nRF52840) with a SparkFun ADXL362 accelerometer samples hand movement at 100Hz for 10 seconds. The user presses a button to begin.
2. **Streaming** — the Arduino sends X, Y, Z acceleration data over serial to the Python app, one second at a time.
3. **Inference** — each second of data is fed into a trained Keras CNN (`parkinsonsEye.keras`) which outputs a Parkinson's probability (0–100%).
4. **Results** — after 10 seconds, the app displays the average probability, standard deviation, a final diagnosis, and a full XYZ accelerometer graph.

---

## Hardware

| Component | Details |
|---|---|
| Microcontroller | Adafruit ItsyBitsy nRF52840 |
| Accelerometer | SparkFun ADXL362 (SPI, ±2g, 100Hz) |
| Button | Push button on pin A3, pulled high |

**Wiring (ADXL362 → ItsyBitsy):**

| ADXL362 | ItsyBitsy |
|---|---|
| VDD | 3.3V |
| GND | GND |
| CS | Pin 2 |
| MOSI | Pin 11 |
| MISO | Pin 12 |
| SCLK | Pin 13 |
| Button | A3 → GND |

---

## Setup

### 1. Flash the Arduino

Open `parkinsonsMLDataCollection/parkinsonsMLDataCollection.ino` in the Arduino IDE.

Install the required library:
- **SparkFun ADXL362** (available in the Arduino Library Manager)

Flash to the ItsyBitsy nRF52840.

### 2. Install Python dependencies

```bash
pip install cmu-graphics tensorflow scikit-learn pyserial numpy
```

### 3. Set your serial port

In `app.py`, update the port to match your device:

```python
app.collector = ParkinsonsDataCollector(
    port='/dev/cu.usbmodem101',   # change this to your port
    ...
)
```

On Mac, find your port with:
```bash
ls /dev/cu.*
```
On Windows it will be something like `COM3`.

### 4. Run

```bash
python app.py
```

---

## Training your own model

If you want to retrain the CNN on your own data:

1. Collect labelled accelerometer data using the Arduino sketch and save it as `parkinsonsData.json`.

   Each entry in the JSON should follow this format:
   ```json
   {
     "label": "True",
     "data": {
       "x": [0.01, 0.02, ...],
       "y": [0.03, 0.01, ...],
       "z": [0.99, 0.98, ...]
     }
   }
   ```
   Use `"True"` for Parkinson's indicators and `"False"` for normal movement.

2. Run the trainer:
   ```bash
   python parkinsonsTrainer.py
   ```

   This will:
   - Load and validate `parkinsonsData.json`
   - Standardise all sequences to 100 samples
   - Train a 1D CNN (3 conv blocks → dense layers → softmax)
   - Save the best model as `parkinsonsEye.keras`
   - Save the label encoder as `labelEncoder.pkl`

---

## Project structure

```
parkinsonsEye-main/
├── app.py                              # Main app (CMU Graphics GUI + serial + inference)
├── parkinsonsTrainer.py                # CNN training pipeline
├── parkinsonsData.json                 # Labelled accelerometer training data
├── parkinsonsEye.keras                 # Trained model
├── labelEncoder.pkl                    # Saved label encoder
├── plotParkinsonsData.py               # Utility to visualise collected data
├── parkinsonsMLDataCollection/
│   └── parkinsonsMLDataCollection.ino  # Arduino sketch for data collection
└── Extra/
    ├── getAccelerometerData.py         # Standalone serial data reader
    └── parkinsonsPredictor.py          # Standalone prediction script
```

---

## Model architecture

A 1D CNN trained on 100-sample windows of triaxial accelerometer data (X, Y, Z):

- Conv1D (64 filters) → BatchNorm → MaxPool → Dropout
- Conv1D (128 filters) → BatchNorm → MaxPool → Dropout
- Conv1D (256 filters) → BatchNorm → MaxPool → Dropout
- Dense (128) → BatchNorm → Dropout
- Dense (64) → Dropout
- Dense (2, softmax) — outputs `[False probability, True probability]`

Trained with Adam, categorical cross-entropy, early stopping (patience 15), and 80/20 stratified train/test split.

---

## Tech stack

- **Python** — application and training pipeline
- **TensorFlow / Keras** — 1D CNN model
- **CMU Graphics** — GUI and animated display
- **scikit-learn** — label encoding, train/test split, evaluation metrics
- **PySerial** — serial communication with the Arduino
- **Arduino (C++)** — ADXL362 data collection firmware
