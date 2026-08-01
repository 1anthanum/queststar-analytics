# QuestStar Analytics Dashboard

An interactive Streamlit dashboard built as a UWP 101Y final project.
It prototypes the planned analytics feature of **QuestStar**, a gamified
task-management web app that awards XP, levels, and daily streaks for
completing small task steps.

## Purpose

The dashboard simulates user activity using QuestStar's actual
gamification rules (step XP by difficulty, level thresholds, streak
bonus and soft-penalty mechanics) and compares two task-scheduling
strategies:

- **Energy-aware scheduling** — hardest tasks are attempted in the
  user's highest-energy time of day, mirroring the app's
  energy-based recommendation rule.
- **Naive FIFO scheduling** — tasks are attempted in arrival order in
  fixed time slots, ignoring the energy profile.

## Intended Audience

Designers and developers of gamified productivity tools, and
data-curious users of such apps.

## Features

- Simulated daily activity with three user personas
- Adjustable simulation settings (seed, days, task load, volatility)
- A toggle for gamification feedback effects on behavior
- Interactive monitor: daily completions, streak events (breaks and
  shield saves), cumulative XP against real level thresholds, and a
  completion-rate heatmap by time of day and difficulty
- Paired strategy comparison on identical simulated conditions
- Downloadable daily and task-level activity logs (CSV)
- A full methods and limitations write-up inside the dashboard

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Data Notice

All observations are simulated. The simulation borrows QuestStar's
real reward rules, but user behavior is a model, not a recording of
real people. The dashboard is a technical-communication prototype,
not a study of real users, and makes no medical or clinical claims.

## Relationship to QuestStar

QuestStar's main application is a separate, private codebase. This
repository contains only the standalone analytics prototype; the game
rule constants here are mirrored from the app's `constants.js` and
`gameLogic.js` so that simulated XP accounting matches the real
product.
