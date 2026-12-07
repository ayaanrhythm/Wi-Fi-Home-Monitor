# Results

## ESP32 model (train_esp32.py)

**Data:** the MMU ESP32 dataset (Lim and Ong, Multimedia University, Data in
Brief 2024). One ESP32 receives from a D-Link router, with 52 subcarriers.
8 volunteers each did every activity 20 times, in 3 room setups (two in
line of sight, one through a wooden wall). Licence is CC BY 4.0.
DOI 10.17632/x4x5xttvwt.1.

**Classes (5):** Walk (both walking directions), Jog (jogging in place),
Bend down (squatting and forward bend), Sit down, Stand. The other 4
activities were dropped because they don't happen at home: jumping jack,
hand swing and bouncing basketball. That leaves 3,360 windows of about
3.5 s each.

**Model:** per-window features (amplitude statistics, relative change per
subcarrier, change spectrum, principal components), then gradient boosted
trees.

**Test:** leave one volunteer out. The model is trained on 7 people and
tested on the 8th, and this is repeated for all 8. Every test window
comes from a person the model never saw.

| Test | Accuracy |
|---|---|
| Unseen volunteer (headline) | **57.9%** (std 7.8%, range 44.5 to 69.3%) |
| Unseen room (train on rooms 1+2, test on room 3) | 33.4% |
| Random 80/20 split (same people in train and test) | 98.1% |
| Chance (5 classes) | 20% |

Per class (unseen volunteer):

| Class | Precision | Recall |
|---|---|---|
| Walk | 0.58 | 0.64 |
| Jog | 0.71 | 0.74 |
| Bend down | 0.54 | 0.52 |
| Sit down | 0.60 | 0.43 |
| Stand | 0.52 | 0.57 |

The most common mistake is Walk and Bend down being mixed up with each
other.

**What this means:**
- The random split looks great (98%) only because the same people are in
  train and test. The model learns each person's signal. The same thing
  inflated the old UT-HAR score (95.8%). So the fair number for a new
  person is about 58%.
- In a room it has never seen, it is barely above chance (33%). A real
  install would need some recordings from that room.
- The confidences it reports are too high. Wrong predictions often show
  over 90%.
- There is no empty-room class and no fall class in this data.

**Saved model:** models/esp32_model.joblib is trained on volunteers 1 to 6
only. On volunteers 7 and 8 it scores 56.0%. replay_esp32.py uses only
volunteers 7 and 8.
