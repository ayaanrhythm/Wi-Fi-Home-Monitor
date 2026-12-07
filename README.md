# La Casa

A camera-free home monitor. It recognizes activities (walking, sitting,
falls, an empty room, ...) from WiFi CSI signals, logs them, and shows them
on a caregiver dashboard with alerts and an AI assistant.

Class project: WiFi-Based Smart Home Activity Monitoring Agent.
Final demo: **Dec 7, 2026**.

## Setup

Needs Python 3.10+ and Git. Run in PowerShell (e.g. the VS Code terminal).

```powershell
git clone <repo-url>
cd wifi-home-monitor
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If `Activate.ps1` says running scripts is disabled, run
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once and try again.

For the AI summary and the assistant, get a free Gemini key at
https://aistudio.google.com/apikey, then:

```powershell
copy .env.example .env
notepad .env                    # paste the key after GEMINI_API_KEY=
```

Without a key the dashboard still works and shows a plain summary instead.

## Get the data and train the models

The datasets and models stay out of git (`data/` and `models/` are
ignored), so run these once after cloning:

```powershell
python download_esp32.py             # MMU ESP32 dataset (~113 MB)
python train_esp32.py                # activity model, tested on unseen people
python download_csibench.py          # falls + empty room from CSI-Bench (~300 MB, needs Kaggle token)
python train_csibench.py             # fall and empty-room models
```

CSI-Bench needs your own Kaggle token: kaggle.com, Settings, API, Create
New Token, then move `kaggle.json` to `%USERPROFILE%\.kaggle\`. Without it
the replay still runs, just without falls and empty-room periods.

The first model, on the UT-HAR dataset, is only shown on the Models page:

```powershell
python download_data.py              # UT-HAR (~380 MB)
python train.py
```

If Google Drive blocks that download, get `UT_HAR.zip` from a teammate and
run `python download_data.py C:\path\to\UT_HAR.zip`.

How well each model does on people it never saw is in RESULTS.md and on
the Models page.

## Run La Casa

```powershell
python replay_esp32.py --days 60     # fill the log with 60 replayed days, ending today
python -m streamlit run app.py       # open the dashboard
```

The replay runs real recordings of people the models never trained on
through the models, and logs what they predict on a made-up daily
schedule. It is not live data, and the dashboard says so. The last day is
the scripted demo day (a long quiet afternoon and a fall at 19:30). The
days before it vary: some have a nap long enough to raise the quiet alert,
a few have a fall, and most are calm. Pick any of them in the calendar.

Run the replay again on the morning of the demo, so the last day is today.
`--end 2026-12-07` ends on another date, and `--day` fills only today.

## Other commands

Activate the venv first in each new terminal (`.\.venv\Scripts\Activate.ps1`).

```powershell
python replay_esp32.py               # stream one replayed clip every 10 s (Ctrl+C to stop)
python show_log.py                   # view the log and alerts in the terminal
python agent.py                      # AI summary of the latest day
python agent.py "When was the fall?" # ask the AI about the log
```

## Remaining tasks

- Live ESP32 data collection and prediction
- Demo script
