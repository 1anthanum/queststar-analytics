"""QuestStar Analytics — Interactive Dashboard.

A prototype of QuestStar's planned analytics feature, built as a
UWP 101Y final project. QuestStar is a gamified task-management web
app that awards XP, levels, and daily streaks for completing small
task steps. This dashboard simulates user activity with the app's
actual gamification rules and compares two task-scheduling
strategies: energy-aware scheduling and naive FIFO scheduling.

All data are simulated. See the "Methods and Limitations" tab.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ────────────────────────────────────────────────────────────────────
# QuestStar game rules — mirrored from the app's src/utils/constants.js
# and src/utils/gameLogic.js, so simulated XP matches the real product.
# ────────────────────────────────────────────────────────────────────

XP_BY_DIFFICULTY = {"easy": 10, "medium": 20, "hard": 35}
QUEST_COMPLETE_BONUS = 50        # awarded when all of the day's tasks are cleared
DAILY_FIRST_WIN_BONUS = 25       # awarded for the first completed task of a day
STREAK_BONUS_PER_DAY = 0.10      # +10% step XP per streak day ...
STREAK_BONUS_MAX = 0.50          # ... capped at +50%
STREAK_BREAK_PENALTY = 2         # streak -2 on a missed day (soft penalty, not reset)

LEVELS = [
    (1, 0, "Novice Adventurer"),
    (2, 100, "Apprentice Hero"),
    (3, 250, "Steady Strider"),
    (4, 500, "Iron Will"),
    (5, 800, "Efficient Executor"),
    (6, 1200, "Focus Master"),
    (7, 1800, "Habit Forger"),
    (8, 2500, "Unstoppable"),
    (9, 3500, "Legendary Conqueror"),
    (10, 5000, "Ultimate Champion"),
]

BUCKETS = ["morning", "afternoon", "evening"]
DIFFICULTIES = ["easy", "medium", "hard"]
DIFFICULTY_MIX = [0.45, 0.35, 0.20]  # share of easy / medium / hard tasks

# Model assumption: how strongly completion odds react to energy, by
# difficulty. Harder tasks are modeled as more energy-sensitive, which
# is the design premise behind QuestStar's energy-aware recommendations.
ENERGY_SENSITIVITY = {"easy": 0.35, "medium": 1.0, "hard": 1.7}

# Below this daily motivation the simulated user does not open the app at
# all — the main source of zero-completion days and streak events.
SKIP_THRESHOLD = 0.30

STRATEGY_ENERGY = "Energy-aware scheduling"
STRATEGY_NAIVE = "Naive FIFO scheduling"
STRATEGIES = [STRATEGY_ENERGY, STRATEGY_NAIVE]

# ────────────────────────────────────────────────────────────────────
# Visual identity — validated categorical palette (fixed assignment:
# each strategy keeps its color everywhere). Status colors are reserved
# for streak events and never reused as series colors.
# ────────────────────────────────────────────────────────────────────

SERIES_COLOR = {
    STRATEGY_ENERGY: "#2a78d6",  # categorical slot 1 (blue)
    STRATEGY_NAIVE: "#eb6834",   # categorical slot 2 (orange)
}
STATUS_GOOD = "#0ca30c"          # shield save (good event)
STATUS_CRITICAL = "#d03b3b"      # streak break (critical event)
INK_PRIMARY = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRIDLINE = "#e1e0d9"
BASELINE = "#c3c2b7"
SURFACE = "#fcfcfb"
FONT_STACK = 'system-ui, -apple-system, "Segoe UI", sans-serif'

# One-hue sequential ramp (blue), capped so dark ink stays readable on
# every heatmap cell.
SEQUENTIAL_BLUES = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#6da7ec", "#3987e5", "#2a78d6"]

PERSONAS = {
    "Steady Lark": {
        "energy": {"morning": 0.80, "afternoon": 0.55, "evening": 0.35},
        "weekend_shift": {"morning": -0.10, "afternoon": 0.00, "evening": 0.05},
        "persistence": 0.55,
        "volatility_scale": 1.0,
        "burst_amplitude": 0.0,
        "description": "High morning energy that fades through the day.",
    },
    "Night Owl": {
        "energy": {"morning": 0.30, "afternoon": 0.55, "evening": 0.85},
        "weekend_shift": {"morning": -0.05, "afternoon": 0.00, "evening": 0.05},
        "persistence": 0.55,
        "volatility_scale": 1.0,
        "burst_amplitude": 0.0,
        "description": "Energy builds toward the evening.",
    },
    "Burst-and-Rest": {
        "energy": {"morning": 0.60, "afternoon": 0.50, "evening": 0.55},
        "weekend_shift": {"morning": 0.00, "afternoon": 0.00, "evening": 0.00},
        "persistence": 0.35,
        "volatility_scale": 1.4,
        "burst_amplitude": 0.22,
        "description": "Motivation cycles between high-output bursts and rest days.",
    },
}


# ────────────────────────────────────────────────────────────────────
# Simulation
# ────────────────────────────────────────────────────────────────────

def get_level(xp: float) -> tuple[int, str]:
    """Return (level number, level title) for a total XP value."""
    current = LEVELS[0]
    for level in LEVELS:
        if xp >= level[1]:
            current = level
        else:
            break
    return current[0], current[2]


def run_strategy(
    strategy: str,
    workload: dict,
    gamification_on: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Simulate one scheduling strategy over a pre-drawn workload.

    The workload contains every random draw (task difficulties, energy
    values, motivation noise, and per-task completion draws), so both
    strategies face identical conditions and identical luck. Differences
    in outcomes are therefore attributable to scheduling alone.
    """
    days = workload["days"]
    tasks_per_day = workload["tasks_per_day"]
    persona = PERSONAS[workload["persona"]]
    dates = workload["dates"]
    energy = workload["energy"]                    # (days, 3)
    difficulties = workload["difficulties"]        # (days, K)
    completion_draws = workload["completion_draws"]  # (days, K)
    motivation_noise = workload["motivation_noise"]  # (days,)
    burst = workload["burst"]                      # (days,)

    streak = 0
    shield_week = -1          # calendar week in which the shield was last used
    prev_motivation = 0.55
    yesterday_active = True   # neutral starting assumption

    daily_rows: list[dict] = []
    task_rows: list[dict] = []
    cumulative_xp = 0

    for d in range(days):
        # Daily motivation: mean-reverting with persona persistence, an
        # optional burst cycle, noise, and (optionally) gamification
        # feedback from the current streak and yesterday's activity.
        motivation = (
            0.5
            + persona["persistence"] * (prev_motivation - 0.5)
            + burst[d]
            + motivation_noise[d]
        )
        if gamification_on:
            motivation += 0.08 * min(streak, 7) / 7.0
            motivation += 0.05 if yesterday_active else -0.03
        motivation = float(np.clip(motivation, 0.10, 0.95))
        day_skipped = motivation < SKIP_THRESHOLD

        # Bucket assignment differs by strategy.
        day_difficulties = list(difficulties[d])
        task_order = list(range(tasks_per_day))
        if strategy == STRATEGY_ENERGY:
            # Hardest tasks are attempted in the highest-energy bucket
            # (mirrors QuestStar's high→hard recommendation rule).
            task_order.sort(
                key=lambda i: DIFFICULTIES.index(day_difficulties[i]),
                reverse=True,
            )
            bucket_rank = list(np.argsort(-energy[d]))
        else:
            # FIFO: arrival order, fixed morning→afternoon→evening slots,
            # ignoring the user's energy profile.
            bucket_rank = [0, 1, 2]

        streak_multiplier = 1.0 + min(streak * STREAK_BONUS_PER_DAY, STREAK_BONUS_MAX)
        completions = 0
        first_win_done = False
        xp_today = 0

        for slot, task_index in enumerate(task_order):
            difficulty = day_difficulties[task_index]
            bucket_index = int(bucket_rank[slot * 3 // tasks_per_day])
            bucket_energy = float(energy[d][bucket_index])

            if day_skipped:
                probability = 0.0
                completed = False
            else:
                probability = motivation * (
                    0.30 + 0.65 * bucket_energy ** ENERGY_SENSITIVITY[difficulty]
                )
                if gamification_on and first_win_done:
                    probability += 0.08  # first-win momentum for the rest of the day
                probability = float(np.clip(probability, 0.03, 0.97))
                completed = bool(completion_draws[d][task_index] < probability)
            xp_gain = 0
            if completed:
                completions += 1
                xp_gain = round(XP_BY_DIFFICULTY[difficulty] * streak_multiplier)
                if not first_win_done:
                    xp_gain += DAILY_FIRST_WIN_BONUS
                    first_win_done = True
            xp_today += xp_gain

            task_rows.append(
                {
                    "date": dates[d],
                    "strategy": strategy,
                    "time_of_day": BUCKETS[bucket_index],
                    "difficulty": difficulty,
                    "energy": round(bucket_energy, 3),
                    "attempted": not day_skipped,
                    "completion_probability": round(probability, 3),
                    "completed": completed,
                    "xp_gained": xp_gain,
                }
            )

        all_clear = completions == tasks_per_day
        if all_clear:
            xp_today += QUEST_COMPLETE_BONUS

        # Streak update, mirroring QuestStar's rules in simplified form:
        # an active day extends the streak; a missed day consumes the
        # weekly streak shield if it is available, otherwise the streak
        # drops by 2 (soft penalty) rather than resetting to zero.
        shield_used = False
        streak_break = False
        if completions > 0:
            streak += 1
        else:
            week = d // 7
            if shield_week != week:
                shield_week = week
                shield_used = True
            else:
                streak = max(0, streak - STREAK_BREAK_PENALTY)
                streak_break = True

        cumulative_xp += xp_today
        daily_rows.append(
            {
                "date": dates[d],
                "strategy": strategy,
                "completions": completions,
                "attempts": tasks_per_day,
                "xp_gained": xp_today,
                "cumulative_xp": cumulative_xp,
                "streak": streak,
                "motivation": round(motivation, 3),
                "skipped": day_skipped,
                "all_clear": all_clear,
                "shield_used": shield_used,
                "streak_break": streak_break,
            }
        )

        prev_motivation = motivation
        yesterday_active = completions > 0

    return pd.DataFrame(daily_rows), pd.DataFrame(task_rows)


@st.cache_data(show_spinner=False)
def run_simulation(
    seed: int,
    days: int,
    persona_name: str,
    tasks_per_day: int,
    volatility: float,
    gamification_on: bool,
) -> dict:
    """Draw one shared workload, then run both strategies on it."""
    persona = PERSONAS[persona_name]
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2026-05-04", periods=days, freq="D")  # starts on a Monday

    energy = np.zeros((days, 3))
    for d in range(days):
        weekend = dates[d].dayofweek >= 5
        for b, bucket in enumerate(BUCKETS):
            base = persona["energy"][bucket]
            if weekend:
                base += persona["weekend_shift"][bucket]
            energy[d, b] = np.clip(base + rng.normal(0, 0.08), 0.05, 0.95)

    workload = {
        "days": days,
        "tasks_per_day": tasks_per_day,
        "persona": persona_name,
        "dates": dates,
        "energy": energy,
        "difficulties": rng.choice(
            DIFFICULTIES, size=(days, tasks_per_day), p=DIFFICULTY_MIX
        ),
        "completion_draws": rng.uniform(size=(days, tasks_per_day)),
        "motivation_noise": rng.normal(
            0, volatility * persona["volatility_scale"], size=days
        ),
        "burst": persona["burst_amplitude"]
        * np.sin(2 * np.pi * np.arange(days) / 6.0),
    }

    results = {}
    for strategy in STRATEGIES:
        daily, tasks = run_strategy(strategy, workload, gamification_on)
        results[strategy] = {"daily": daily, "tasks": tasks}
    return results


def summarize(daily: pd.DataFrame, tasks: pd.DataFrame) -> dict:
    """Compute headline metrics for one strategy run."""
    completed = int(tasks["completed"].sum())
    attempts = int(len(tasks))
    hard = tasks[tasks["difficulty"] == "hard"]
    hard_completed = int(hard["completed"].sum())
    total_xp = int(daily["xp_gained"].sum())
    level_number, level_title = get_level(total_xp)
    return {
        "Completion rate": completed / attempts if attempts else 0.0,
        "Hard-task completion rate": (
            hard_completed / len(hard) if len(hard) else 0.0
        ),
        "Total XP": total_xp,
        "Level reached": f"L{level_number} — {level_title}",
        "Longest streak (days)": int(daily["streak"].max()),
        "Final streak (days)": int(daily["streak"].iloc[-1]),
        "Zero-completion days": int((daily["completions"] == 0).sum()),
        "All-clear days": int(daily["all_clear"].sum()),
        "Avg completions per day": float(daily["completions"].mean()),
    }


# ────────────────────────────────────────────────────────────────────
# Figure helpers — one visual system for every chart
# ────────────────────────────────────────────────────────────────────

def style_figure(fig: go.Figure, height: int = 380, unified: bool = False) -> go.Figure:
    """Apply the shared chart chrome: quiet grid, muted axes, one x-axis."""
    fig.update_layout(
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        font=dict(family=FONT_STACK, color=INK_PRIMARY, size=13),
        margin=dict(l=10, r=16, t=36, b=10),
        height=height,
        hovermode="x unified" if unified else "closest",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            x=0,
            font=dict(color=INK_SECONDARY, size=12),
        ),
        hoverlabel=dict(font=dict(family=FONT_STACK)),
    )
    axis_style = dict(
        gridcolor=GRIDLINE,
        linecolor=BASELINE,
        tickcolor=BASELINE,
        tickfont=dict(color=INK_MUTED, size=11),
        title_font=dict(color=INK_SECONDARY, size=12),
        zeroline=False,
    )
    fig.update_xaxes(**axis_style)
    fig.update_yaxes(**axis_style)
    return fig


def show(fig: go.Figure) -> None:
    st.plotly_chart(fig, width="stretch")


# ────────────────────────────────────────────────────────────────────
# Page setup and sidebar controls
# ────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="QuestStar Analytics Dashboard",
    page_icon="⭐",
    layout="wide",
)

st.title("QuestStar Analytics Dashboard")
st.caption(
    "An interactive prototype of QuestStar's planned analytics feature — "
    "exploring how energy-aware task scheduling interacts with gamified "
    "progression (XP, levels, streaks). All data are simulated."
)

with st.sidebar:
    st.header("Simulation Settings")
    st.caption("Every control re-runs the simulation across all tabs.")

    seed = st.number_input("Random seed", min_value=0, max_value=9999, value=42)
    days = st.slider("Days simulated", min_value=30, max_value=180, value=90, step=15)
    persona_name = st.selectbox("User persona", list(PERSONAS.keys()), index=2)
    st.caption(PERSONAS[persona_name]["description"])
    tasks_per_day = st.slider("Tasks per day", min_value=2, max_value=8, value=4)
    volatility = st.slider(
        "Motivation volatility",
        min_value=0.05,
        max_value=0.40,
        value=0.15,
        step=0.01,
        help="Day-to-day randomness in motivation. Higher values mean less predictable behavior.",
    )

    st.divider()

    gamification_on = st.toggle(
        "Gamification feedback influences behavior",
        value=True,
        help=(
            "When on, the simulated user's motivation responds to their "
            "streak and to completing a first task each day. XP accounting "
            "always follows QuestStar's rules; this switch only controls "
            "the behavioral feedback loop."
        ),
    )
    selected_strategy = st.selectbox("Strategy shown in the Monitor tab", STRATEGIES)

results = run_simulation(
    int(seed), int(days), persona_name, int(tasks_per_day), float(volatility), bool(gamification_on)
)
daily = results[selected_strategy]["daily"]
tasks = results[selected_strategy]["tasks"]
metrics = summarize(daily, tasks)
strategy_color = SERIES_COLOR[selected_strategy]

overview_tab, monitor_tab, comparison_tab, methods_tab = st.tabs(
    ["Overview", "Interactive Monitor", "Strategy Comparison", "Methods and Limitations"]
)

# ────────────────────────────────────────────────────────────────────
# Tab 1 — Overview
# ────────────────────────────────────────────────────────────────────

with overview_tab:
    st.header("Purpose")
    st.write(
        """
        QuestStar is a gamified task-management web app that helps users
        break large goals into small steps and rewards each completed step
        with experience points (XP), levels, and daily streaks. The app's
        roadmap includes a data-visualization dashboard (XP curves, habit
        heatmaps, streak history) that has not yet been built; this
        dashboard is an interactive prototype of that feature.

        It is written for designers and developers of gamified
        productivity tools, and for data-curious users of such apps, who
        want to see how scheduling choices interact with gamified
        progression. The central question it explores: **does scheduling
        tasks around a user's energy profile change outcomes, compared
        with working through tasks in arrival order?**
        """
    )

    st.header("How to Use This Dashboard")
    st.markdown(
        """
        1. Use the **sidebar** to set the simulation: random seed, number
           of days, user persona, daily task load, and motivation
           volatility.
        2. Toggle **gamification feedback** to see how streak and
           first-win mechanics affect simulated behavior.
        3. Open the **Interactive Monitor** tab to inspect one strategy's
           day-by-day activity, streak events, and level progress.
        4. Open the **Strategy Comparison** tab to compare both
           scheduling strategies on identical simulated conditions.
        5. Read **Methods and Limitations** for how the data are
           generated and how far the results can be interpreted.
        6. Download the daily or task-level activity log as CSV from the
           Monitor tab.
        """
    )

    st.info(
        "**Data notice** — every observation in this dashboard is simulated. "
        "The simulation borrows QuestStar's real gamification rules (XP "
        "values, level thresholds, streak mechanics), but the user behavior "
        "is a model, not a recording of real people. No conclusions about "
        "real users, and no medical or clinical claims, should be drawn "
        "from it."
    )

    st.subheader(f"Headline results — {selected_strategy}")
    columns = st.columns(4)
    columns[0].metric("Completion rate", f"{metrics['Completion rate']:.0%}")
    columns[1].metric("Total XP", f"{metrics['Total XP']:,}")
    columns[2].metric("Level reached", metrics["Level reached"].split(" — ")[0],
                      help=metrics["Level reached"])
    columns[3].metric("Longest streak", f"{metrics['Longest streak (days)']} days")
    st.caption(
        "Figures reflect the sidebar settings and the strategy selected for "
        "the Monitor tab. Change either to see these numbers update."
    )

# ────────────────────────────────────────────────────────────────────
# Tab 2 — Interactive Monitor
# ────────────────────────────────────────────────────────────────────

with monitor_tab:
    st.header(f"Interactive Monitor — {selected_strategy}")

    left, right = st.columns(2)

    with left:
        st.subheader("Daily completed tasks")
        completions_figure = go.Figure(
            go.Bar(
                x=daily["date"],
                y=daily["completions"],
                marker_color=strategy_color,
                marker_line_width=0,
                name="Completed tasks",
                hovertemplate="%{y} of "
                + str(int(tasks_per_day))
                + " tasks completed<extra></extra>",
            )
        )
        completions_figure.add_hline(
            y=int(tasks_per_day),
            line_dash="dot",
            line_color=BASELINE,
            annotation_text="daily task load",
            annotation_font=dict(color=INK_MUTED, size=11),
        )
        completions_figure.update_layout(
            bargap=0.35,
            xaxis_title="Date",
            yaxis_title="Tasks completed",
            showlegend=False,
        )
        show(style_figure(completions_figure, height=340, unified=True))
        st.caption(
            "Each bar is one simulated day; the dotted line marks the daily "
            "task load. Days with no bar are zero-completion days, which "
            "put the streak at risk."
        )

    with right:
        st.subheader("Streak trajectory and events")
        streak_figure = go.Figure()
        streak_figure.add_trace(
            go.Scatter(
                x=daily["date"],
                y=daily["streak"],
                mode="lines",
                name="Streak (days)",
                line=dict(width=2, color=strategy_color),
                hovertemplate="Streak: %{y} days<extra></extra>",
            )
        )
        breaks = daily[daily["streak_break"]]
        streak_figure.add_trace(
            go.Scatter(
                x=breaks["date"],
                y=breaks["streak"],
                mode="markers",
                name=f"Streak break (−{STREAK_BREAK_PENALTY})",
                marker=dict(symbol="x", size=9, color=STATUS_CRITICAL),
                hovertemplate="Streak break<extra></extra>",
            )
        )
        shields = daily[daily["shield_used"]]
        streak_figure.add_trace(
            go.Scatter(
                x=shields["date"],
                y=shields["streak"],
                mode="markers",
                name="Shield save",
                marker=dict(
                    symbol="diamond-open",
                    size=10,
                    color=STATUS_GOOD,
                    line=dict(width=2),
                ),
                hovertemplate="Weekly shield used<extra></extra>",
            )
        )
        streak_figure.update_layout(xaxis_title="Date", yaxis_title="Streak (days)")
        show(style_figure(streak_figure, height=340, unified=True))
        st.caption(
            "The line tracks the daily streak. A red × marks a missed day "
            "that cost streak points; a green diamond marks a missed day "
            "rescued by the once-per-week streak shield, mirroring "
            "QuestStar's soft-penalty design."
        )

    left2, right2 = st.columns(2)

    with left2:
        st.subheader("Cumulative XP and level progress")
        xp_figure = go.Figure(
            go.Scatter(
                x=daily["date"],
                y=daily["cumulative_xp"],
                mode="lines",
                name="Cumulative XP",
                line=dict(width=2, color=strategy_color),
                hovertemplate="%{y:,} XP<extra></extra>",
            )
        )
        max_xp = float(daily["cumulative_xp"].max())
        minimum_gap = 0.08 * max_xp  # keep labels from overlapping
        last_labeled = -minimum_gap
        for level_number, threshold, title in LEVELS:
            in_range = 0.05 * max_xp <= threshold <= max_xp * 1.15
            if in_range and threshold - last_labeled >= minimum_gap:
                xp_figure.add_hline(
                    y=threshold, line_color=GRIDLINE, line_width=1
                )
                xp_figure.add_annotation(
                    x=1.0,
                    xref="paper",
                    y=threshold,
                    text=f"L{level_number} {title}",
                    showarrow=False,
                    xanchor="right",
                    yanchor="bottom",
                    font=dict(color=INK_MUTED, size=10),
                )
                last_labeled = threshold
        xp_figure.update_layout(
            xaxis_title="Date", yaxis_title="Cumulative XP", showlegend=False
        )
        show(style_figure(xp_figure, height=340, unified=True))
        st.caption(
            "Accumulated XP under QuestStar's real reward rules (step XP by "
            "difficulty, streak bonus up to +50%, first-win and all-clear "
            "bonuses). Horizontal lines mark the app's actual level "
            "thresholds."
        )

    with right2:
        st.subheader("Completion rate by time of day and difficulty")
        attempted_tasks = tasks[tasks["attempted"]]
        heat = (
            attempted_tasks.groupby(
                ["difficulty", "time_of_day"], observed=True
            )["completed"]
            .mean()
            .unstack()
            .reindex(index=DIFFICULTIES, columns=BUCKETS)
        )
        heat_figure = go.Figure(
            go.Heatmap(
                z=heat.to_numpy(),
                x=[b.capitalize() for b in BUCKETS],
                y=[d.capitalize() for d in DIFFICULTIES],
                zmin=0,
                zmax=1,
                colorscale=[
                    [i / (len(SEQUENTIAL_BLUES) - 1), c]
                    for i, c in enumerate(SEQUENTIAL_BLUES)
                ],
                showscale=False,
                xgap=2,
                ygap=2,
                texttemplate="%{z:.0%}",
                textfont=dict(color=INK_PRIMARY, size=13),
                hovertemplate=(
                    "%{y} tasks, %{x}: %{z:.0%} completed<extra></extra>"
                ),
            )
        )
        heat_values = heat.to_numpy()
        for row_index, difficulty in enumerate(DIFFICULTIES):
            for column_index, bucket in enumerate(BUCKETS):
                if np.isnan(heat_values[row_index][column_index]):
                    heat_figure.add_annotation(
                        x=bucket.capitalize(),
                        y=difficulty.capitalize(),
                        text="no tasks",
                        showarrow=False,
                        font=dict(color=INK_MUTED, size=11),
                    )
        heat_figure.update_layout(
            xaxis_title="Time of day", yaxis_title="Task difficulty"
        )
        show(style_figure(heat_figure, height=340))
        st.caption(
            "Share of attempted tasks completed in each cell (labeled "
            "directly; darker blue = higher). An empty cell means the "
            "selected strategy never scheduled that difficulty at that time "
            "of day — under energy-aware scheduling, hard tasks cluster in "
            "high-energy buckets, which is where the two strategies diverge."
        )

    st.subheader("Evaluation metrics")
    metric_columns = st.columns(6)
    metric_columns[0].metric("Completion rate", f"{metrics['Completion rate']:.1%}")
    metric_columns[1].metric(
        "Hard-task rate", f"{metrics['Hard-task completion rate']:.1%}"
    )
    metric_columns[2].metric("Total XP", f"{metrics['Total XP']:,}")
    metric_columns[3].metric("Longest streak", metrics["Longest streak (days)"])
    metric_columns[4].metric("Zero days", metrics["Zero-completion days"])
    metric_columns[5].metric("All-clear days", metrics["All-clear days"])

    st.subheader("Activity log")
    st.dataframe(
        daily[
            [
                "date",
                "completions",
                "attempts",
                "xp_gained",
                "cumulative_xp",
                "streak",
                "motivation",
                "skipped",
                "all_clear",
                "shield_used",
                "streak_break",
            ]
        ],
        width="stretch",
        hide_index=True,
        column_config={
            "date": st.column_config.DateColumn("Date"),
            "completions": st.column_config.NumberColumn("Completed"),
            "attempts": st.column_config.NumberColumn("Attempted"),
            "xp_gained": st.column_config.NumberColumn("XP gained"),
            "cumulative_xp": st.column_config.NumberColumn("Cumulative XP"),
            "streak": st.column_config.NumberColumn("Streak"),
            "motivation": st.column_config.NumberColumn("Motivation", format="%.2f"),
            "skipped": st.column_config.CheckboxColumn("Skipped"),
            "all_clear": st.column_config.CheckboxColumn("All clear"),
            "shield_used": st.column_config.CheckboxColumn("Shield used"),
            "streak_break": st.column_config.CheckboxColumn("Streak break"),
        },
    )

    download_left, download_right = st.columns(2)
    download_left.download_button(
        "Download daily log as CSV",
        data=daily.to_csv(index=False),
        file_name="queststar_daily_log.csv",
        mime="text/csv",
    )
    download_right.download_button(
        "Download task-level log as CSV",
        data=tasks.to_csv(index=False),
        file_name="queststar_task_log.csv",
        mime="text/csv",
    )

# ────────────────────────────────────────────────────────────────────
# Tab 3 — Strategy Comparison
# ────────────────────────────────────────────────────────────────────

with comparison_tab:
    st.header("Strategy Comparison")
    st.write(
        """
        Both strategies are run on the **identical** simulated workload —
        the same tasks, the same energy profile, the same motivation
        noise, and the same per-task random draws (a paired design using
        common random numbers). Any difference in outcomes is therefore
        attributable to scheduling alone, within the model's assumptions.

        **Energy-aware scheduling** attempts the hardest tasks in the
        user's highest-energy time of day, mirroring QuestStar's
        energy-based recommendation rule (high energy → hard task).
        **Naive FIFO scheduling** works through tasks in arrival order
        across fixed morning → afternoon → evening slots, ignoring the
        energy profile.
        """
    )

    summaries = {
        strategy: summarize(results[strategy]["daily"], results[strategy]["tasks"])
        for strategy in STRATEGIES
    }

    delta_columns = st.columns(3)
    hard_delta = (
        summaries[STRATEGY_ENERGY]["Hard-task completion rate"]
        - summaries[STRATEGY_NAIVE]["Hard-task completion rate"]
    )
    overall_delta = (
        summaries[STRATEGY_ENERGY]["Completion rate"]
        - summaries[STRATEGY_NAIVE]["Completion rate"]
    )
    xp_delta = (
        summaries[STRATEGY_ENERGY]["Total XP"] - summaries[STRATEGY_NAIVE]["Total XP"]
    )
    delta_columns[0].metric(
        "Hard-task completion (energy-aware)",
        f"{summaries[STRATEGY_ENERGY]['Hard-task completion rate']:.1%}",
        delta=f"{hard_delta:+.1%} vs FIFO",
    )
    delta_columns[1].metric(
        "Overall completion (energy-aware)",
        f"{summaries[STRATEGY_ENERGY]['Completion rate']:.1%}",
        delta=f"{overall_delta:+.1%} vs FIFO",
    )
    delta_columns[2].metric(
        "Total XP (energy-aware)",
        f"{summaries[STRATEGY_ENERGY]['Total XP']:,}",
        delta=f"{xp_delta:+,} vs FIFO",
    )

    st.subheader("Cumulative XP under each strategy")
    xp_compare_figure = go.Figure()
    for strategy in STRATEGIES:
        strategy_daily = results[strategy]["daily"]
        xp_compare_figure.add_trace(
            go.Scatter(
                x=strategy_daily["date"],
                y=strategy_daily["cumulative_xp"],
                mode="lines",
                name=strategy,
                line=dict(width=2, color=SERIES_COLOR[strategy]),
                hovertemplate="%{y:,} XP<extra>" + strategy + "</extra>",
            )
        )
    xp_compare_figure.update_layout(xaxis_title="Date", yaxis_title="Cumulative XP")
    show(style_figure(xp_compare_figure, height=380, unified=True))
    st.caption(
        "Blue is energy-aware scheduling; orange is naive FIFO. Because "
        "streak bonuses compound, small daily differences in completions "
        "can widen into a visible XP gap over time."
    )

    st.subheader("Metric-by-metric view")
    comparison_table = pd.DataFrame(
        {
            "Metric": list(summaries[STRATEGY_ENERGY].keys()),
            STRATEGY_ENERGY: list(summaries[STRATEGY_ENERGY].values()),
            STRATEGY_NAIVE: list(summaries[STRATEGY_NAIVE].values()),
        }
    )

    def format_metric_value(metric: str, value) -> str:
        if isinstance(value, str):
            return value
        if "rate" in metric.lower():
            return f"{value:.1%}"
        if isinstance(value, float):
            return f"{value:.2f}"
        return f"{value:,}"

    display_table = comparison_table.copy()
    for column in STRATEGIES:
        display_table[column] = [
            format_metric_value(metric, value)
            for metric, value in zip(display_table["Metric"], display_table[column])
        ]
    st.dataframe(display_table, width="stretch", hide_index=True)

    numeric_metrics = [
        "Completion rate",
        "Hard-task completion rate",
        "Total XP",
        "Longest streak (days)",
        "Zero-completion days",
        "All-clear days",
        "Avg completions per day",
    ]
    selected_metric = st.selectbox("Metric to visualize", numeric_metrics)
    metric_values = [summaries[strategy][selected_metric] for strategy in STRATEGIES]
    is_rate = "rate" in selected_metric.lower()
    bar_figure = go.Figure(
        go.Bar(
            x=STRATEGIES,
            y=metric_values,
            marker_color=[SERIES_COLOR[strategy] for strategy in STRATEGIES],
            marker_line_width=0,
            width=0.45,
            text=[f"{v:.1%}" if is_rate else f"{v:,.2f}".rstrip("0").rstrip(".")
                  for v in metric_values],
            textposition="outside",
            textfont=dict(color=INK_SECONDARY, size=13),
            hovertemplate="%{x}: %{text}<extra></extra>",
        )
    )
    bar_figure.update_layout(
        xaxis_title="Strategy",
        yaxis_title=selected_metric,
        showlegend=False,
        bargap=0.4,
    )
    if is_rate:
        bar_figure.update_yaxes(tickformat=".0%", range=[0, 1.05])
    show(style_figure(bar_figure, height=360))
    st.caption(
        "Direct comparison on the selected metric. Values are labeled on "
        "the bars; strategy colors are fixed across every chart in this "
        "dashboard, so blue always means energy-aware and orange always "
        "means FIFO."
    )

    st.write(
        """
        **How to read this comparison.** The completion rate is the share
        of assigned tasks finished; the hard-task rate isolates the most
        energy-sensitive tasks, where scheduling should matter most. XP
        and streak metrics show how behavioral differences compound
        through QuestStar's reward rules. Because the simulation *assumes*
        harder tasks are more energy-sensitive, the comparison shows the
        size and mechanics of the effect under that assumption — it does
        not prove the assumption itself (see Methods and Limitations).
        """
    )

# ────────────────────────────────────────────────────────────────────
# Tab 4 — Methods and Limitations
# ────────────────────────────────────────────────────────────────────

with methods_tab:
    st.header("Data Generation")
    st.write(
        """
        Each simulated day has an energy level for three time-of-day
        buckets (morning, afternoon, evening), drawn from the selected
        persona's profile with weekend adjustments and random variation.
        Daily motivation follows a mean-reverting process with
        persona-specific persistence and volatility; the Burst-and-Rest
        persona adds a multi-day motivation cycle. When gamification
        feedback is enabled, motivation also responds to the current
        streak and to whether the previous day was active — a simple
        model of the consistency and momentum effects that streak
        mechanics are designed to create. On days when motivation falls
        below a threshold (0.30), the simulated user does not open the
        app at all: no tasks are attempted, which is how zero-completion
        days, streak breaks, and shield saves arise.

        Each task's completion is a random draw against a probability
        that increases with motivation and with the energy of its
        assigned time bucket:
        """
    )
    st.latex(
        r"p \;=\; \operatorname{clip}\!\Big(m \cdot \big(0.30 + 0.65\, e^{\,w(d)}\big)"
        r" \;+\; \text{momentum},\; 0.03,\; 0.97\Big)"
    )
    st.write(
        """
        where *m* is daily motivation, *e* is bucket energy, and *w(d)*
        is an exponent by difficulty (easy 0.35, medium 1.0, hard 1.7) —
        the model's key assumption that **harder tasks are more sensitive
        to energy**. After the first completed task of a day, remaining
        tasks receive a small momentum bonus, modeling QuestStar's
        "daily first win" design.
        """
    )

    st.header("Game Rules Mirrored from QuestStar")
    st.markdown(
        """
        | Rule | Value in QuestStar |
        |---|---|
        | Step XP (easy / medium / hard) | 10 / 20 / 35 |
        | Quest complete bonus | +50 XP |
        | Daily first win | +25 XP |
        | Streak XP bonus | +10% per day, capped at +50% |
        | Streak break | −2 days (soft penalty, not a reset) |
        | Streak shield | 1 per week, prevents one break |
        | Levels | 10 levels, from 0 XP (Novice Adventurer) to 5,000 XP (Ultimate Champion) |
        """
    )
    st.caption(
        "Values mirrored from the QuestStar source code "
        "(src/utils/constants.js and src/utils/gameLogic.js), so the "
        "dashboard's XP accounting matches the real product."
    )

    st.header("Scheduling Strategies")
    st.write(
        """
        **Energy-aware scheduling** sorts each day's tasks from hardest
        to easiest and assigns them to time buckets from highest to
        lowest energy, following QuestStar's recommendation rule (high
        energy → hard task). **Naive FIFO scheduling** keeps arrival
        order and fills fixed morning → afternoon → evening slots. Both
        strategies attempt every task; only the *when* differs.
        """
    )

    st.header("Evaluation Metrics")
    st.write(
        """
        **Completion rate** is completed ÷ assigned tasks, counting
        skipped days' tasks as assigned but not completed. The
        **hard-task completion rate** restricts this to hard tasks, where
        the model predicts the largest scheduling effect. **Total XP**
        and **level reached** apply QuestStar's reward rules to the
        simulated activity. **Longest streak**, **zero-completion days**,
        and **all-clear days** describe consistency, which the streak
        mechanic is designed to protect. Comparisons use a paired design:
        both strategies see identical random draws, so differences are
        not sampling noise between two separate simulations.
        """
    )

    st.header("Limitations")
    st.markdown(
        """
        - **All data are simulated.** No real QuestStar users are
          represented, and results say nothing about any individual.
        - **The key assumption is built in.** The simulation *encodes*
          the premise that harder tasks are more energy-sensitive; the
          comparison illustrates that premise's consequences rather than
          proving it. Validating it would require real usage data.
        - **The behavior model is simplified.** Real motivation is not a
          one-parameter process; task difficulty mixes, interruptions,
          deadlines, and life events are not modeled, and the decision to
          skip a day is reduced to a single motivation threshold.
        - **Streak shield timing is simplified** to once per calendar
          week on the first missed day, an approximation of the app's
          rule.
        - **Parameters drive results.** Different personas, volatility,
          or task loads change the size — sometimes the direction — of
          reported differences; the sidebar exists to make that
          sensitivity visible rather than hidden.
        - **XP totals are illustrative.** Quest-type multipliers (bonus
          ×1.5, challenge ×2.0) are not simulated; all tasks are treated
          as daily quests.
        """
    )

    st.header("Responsible Interpretation")
    st.write(
        """
        This dashboard is a design and communication prototype: it shows
        how QuestStar's planned analytics could let users and designers
        reason about scheduling and gamified progression. It is not a
        study of real behavior, and it makes no medical or clinical
        claims about attention, productivity, or any condition. Decisions
        about the real product should be informed by real, consented
        usage data and appropriate review.
        """
    )

st.divider()
st.caption(
    "QuestStar Analytics — simulated-data prototype · Built with Streamlit "
    "and Plotly · UWP 101Y final project"
)



