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
- There is no empty-room class and no fall class in this data. Those come
  from CSI-Bench, below.

**Saved model:** models/esp32_model.joblib is trained on volunteers 1 to 6
only. On volunteers 7 and 8 it scores 56.0%. replay_esp32.py uses only
volunteers 7 and 8.

## Fall model (train_csibench.py)

**Data:** the ESP32 clips from CSI-Bench's fall task (Zhu et al., NeurIPS
2025, Kaggle, CC BY-NC-ND 4.0). That's 494 clips of 5 s each (277 falls,
217 non-falls), 64 subcarriers at 100 Hz, from 9 people in real homes.
CSI-Bench itself marks the ESP32 part as its "hard" fall test.

**Model:** motion energy over time (peak, burst length, movement before
and after the peak) plus the spectrum, then gradient boosted trees.

**Test:** leave one person out (9 people).

| Test | Accuracy |
|---|---|
| Unseen person (headline) | **61.3%** (range 47.5 to 71.4%) |
| Always saying "Fall" | 56.1% |
| Random 80/20 split | about 61% |

Falls: precision 0.63, recall 0.74. Non-falls: 45% are wrongly flagged as
falls.

**What this means:** with this little ESP32 data the fall model is only a
bit better than guessing. Even a random split doesn't help, so the problem
is the amount and noisiness of the data, not overfitting to people. It
catches about 3 of 4 falls but raises many false alarms. That's why the
dashboard treats a fall as a "please check in", not a certainty.

**Saved model:** models/fall_model.joblib is trained without people U19
and U21, who are kept for the replay. On them it scores 55.4%.

## Empty-room model (train_csibench.py)

**Data:** CSI-Bench breathing task: an empty room vs. a person asleep in
it. That's the hardest presence case, because a sleeping person barely
moves. These are smart-home WiFi devices, not ESP32. CSI-Bench has no
ESP32 empty-room data. Only setups that recorded both cases are used, so
the model can't tell them apart by setup instead of by person:
- Home E10, setup "near fridge", 208 subcarriers: 800 empty + 800 asleep
  clips (training).
- Home E09, 240 subcarriers: 300 + 300 clips (testing only). This is a
  different home, person and device type.

Each clip is 10 s at 30 Hz.

**Model:** features that work for any number of subcarriers: the spectrum
in frequency bands (breathing is about 0.2 to 0.5 Hz), how much the signal
varies, and how similarly the subcarriers move. Then gradient boosted
trees.

| Test | Accuracy |
|---|---|
| Unseen home E09 (headline) | **62.3%** |
| Same home, unseen device | 63.2% (std 12.9%) |
| Random split within home E10 | about 76% |
| Chance | 50% |

On the unseen home, it finds 81% of the empty rooms but only 44% of the
sleeping people. It tends to call a still, sleeping person an empty room.

## Replay (replay_esp32.py)

The replay only uses clips the models never trained on:
- activities: MMU volunteers 7 and 8
- falls: CSI-Bench people U19 and U21
- empty room and resting: CSI-Bench home E09

In the scripted day (seed 0), 18 of 40 events are predicted correctly. The
real fall at 19:30 is caught (99%). A non-fall at 19:10 is also flagged as
a possible fall (54%). The quiet-afternoon alert fires as planned. The
mistakes are left in on purpose, so the demo shows what the models can
really do.

`replay_esp32.py --days 60` adds 59 made-up days before the scripted one,
each with its own routine. Over all 60 days (seed 0, ending 2026-12-06),
1,097 of 2,106 events are predicted correctly (52%). 32 days are calm, 15
have a quiet-afternoon alert, and 13 have a possible fall: 5 with a real
fall, and 8 where the fall model raised a false alarm.
