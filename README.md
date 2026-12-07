# WiFi-Based Smart Home Activity Monitoring Agent

Recognizes activities (walking, sitting, falling, ...) and an empty room from
WiFi CSI signals, logs them, and shows them on a dashboard with alerts.
Final demo: **Dec 7, 2026**.

## Setup

Needs Python 3.10+ and Git. Run in PowerShell (e.g. the VS Code terminal).

```powershell
git clone <repo-url>
cd wifi-home-monitor
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python download_data.py         # gets the EHUNAM dataset (~15 GB download, ~210 MB kept)
python train.py                 # trains the model
```

If `Activate.ps1` says running scripts is disabled, run
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once and try again.

For the AI summary and Q&A, get a free Gemini key at
https://aistudio.google.com/apikey, then:

```powershell
copy .env.example .env
notepad .env                    # paste the key after GEMINI_API_KEY=
```

Without a key the dashboard still works and shows a plain summary instead.

## Data

The model is trained on [EHUNAM](https://doi.org/10.6084/m9.figshare.28541225)
(de Armas et al., Scientific Data 2025, CC BY 4.0): Raspberry Pi 4 CSI at 5 GHz,
80 MHz. `download_data.py` pulls only what we use out of the 78 GB zip: two rooms
(classroom and office), all 4 receivers, 7 people, and 7 classes, each recorded for 60 s
per person: Empty, Walk, Stand, Sit, Sit-stand (sitting down and getting up), Jump
and Fall. Every person's block starts with an empty-room capture, so empty and
occupied data come from the same session. Each capture is stored as CSI amplitude
at 100 Hz in 30 subcarrier bands, and cut into 4 s windows for the model.

The download can be stopped and restarted; finished captures are kept.

## Commands

Activate the venv first in each new terminal (`.\.venv\Scripts\Activate.ps1`).

```powershell
python simulate_day.py               # fill the activity log with a simulated day
python show_log.py                   # view the log and alerts in the terminal
python -m streamlit run app.py       # open the dashboard
python agent.py                      # AI summary of the latest day
python agent.py "When was the fall?" # ask the AI about the log
python predict.py                    # try the model on sample windows
```

The test set is two people (c and e) the model never sees in training: 66%
accuracy over 7 classes (80% on the validation person). The empty room is
found 96% of the time; walking is often mistaken for a fall. The test people
are in the same two rooms, so expect lower accuracy in a new home and on ESP32
hardware.

## Remaining tasks

- Record ESP32 data (empty room, activities, staged falls) and retrain on it
- Live ESP32 data collection and prediction
- Measure accuracy on data the model hasn't seen
- Dashboard polish
- Demo script (with the simulated day as a fallback)
