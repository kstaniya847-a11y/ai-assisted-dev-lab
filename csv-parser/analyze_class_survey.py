#!/usr/bin/env python3
"""Answer 30 questions using the Class survey CSV."""

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd


COLUMNS = {
    "section": "Section",
    "sleep": "Hours of sleep last night",
    "drink": "Tea, coffee or neither",
    "food": "Biryani, dosa or pizza, if you could only eat one forever?",
    "language": "Favourite programming language",
    "python": "How comfortable are you with python",
    "ai": "Do you already use AI tools for coding?",
    "git": "How familiar are you with Git",
    "screen": "Daily screen time in hours",
    "commute": "Commute to college in minutes",
    "movie": "Favorite movie watched in 2026",
    "team": "Favourite IPL team",
    "music_platform": "How do you listen to music?",
    "singer": "Favourite singer",
    "music_minutes": (
        "How many minutes did you listen to music in your most recent "
        "Wrapped (Spotify or YouTube Music) - optional"
    ),
}


def category_series(series):
    """Trim text and treat empty strings as missing."""
    return series.astype("string").str.strip().replace("", pd.NA)


def numeric_series(series, minimum, maximum):
    """Convert to numbers and discard missing, nonnumeric, and out-of-range values."""
    values = pd.to_numeric(category_series(series), errors="coerce")
    return values.where(values.between(minimum, maximum))


def parse_music_minutes(value):
    """Read numeric minute reports, including simple hour/minute text."""
    if pd.isna(value):
        return np.nan
    text = str(value).strip().lower().replace(",", "")
    if not text:
        return np.nan

    match = re.fullmatch(r"(\d+(?:\.\d+)?)\s*\+?\s*(?:minutes?|mins?)?", text)
    if match:
        return float(match.group(1))

    hours = re.search(r"(\d+(?:\.\d+)?)\s*(?:hours?|hrs?|h)\b", text)
    minutes = re.search(r"(\d+(?:\.\d+)?)\s*(?:minutes?|mins?|m)\b", text)
    if hours or minutes:
        return (float(hours.group(1)) * 60 if hours else 0) + (
            float(minutes.group(1)) if minutes else 0
        )
    return np.nan


def display_number(value):
    return f"{value:.2f}"


def top_labels(series):
    """Return all most-frequent labels, ignoring case while preserving display text."""
    values = category_series(series).dropna()
    if values.empty:
        return [], 0
    labels = values.drop_duplicates().tolist()
    counts = values.str.casefold().value_counts()
    highest = int(counts.max())
    winners = [
        label
        for label in labels
        if int(counts.get(str(label).casefold(), 0)) == highest
    ]
    return winners, highest


def labels_text(labels):
    return ", ".join(str(label) for label in labels) if labels else "no valid responses"


def mean_text(values, unit):
    valid = values.dropna()
    if valid.empty:
        return "not available (no valid responses)"
    return f"{display_number(valid.mean())} {unit} (n={len(valid)} valid responses)"


def correlation_text(left, right, left_name, right_name):
    paired = pd.concat([left, right], axis=1).dropna()
    if len(paired) < 2:
        return "not available (fewer than 2 valid paired responses)"
    correlation = paired.iloc[:, 0].corr(paired.iloc[:, 1])
    if pd.isna(correlation):
        return f"not available (no variation in the paired values; n={len(paired)})"
    strength = (
        "very weak"
        if abs(correlation) < 0.20
        else "weak"
        if abs(correlation) < 0.40
        else "moderate"
        if abs(correlation) < 0.60
        else "strong"
        if abs(correlation) < 0.80
        else "very strong"
    )
    direction = "positive" if correlation > 0 else "negative" if correlation < 0 else "zero"
    return (
        f"Pearson r={correlation:.3f}, a {strength} {direction} association "
        f"(n={len(paired)} paired responses; correlation does not establish causation)"
    )


def group_means(frame, group_column, value_column, value_name):
    results = []
    grouped = frame.groupby(group_column, dropna=True, sort=True)
    for label, group in grouped:
        values = group[value_column].dropna()
        if not values.empty:
            results.append((label, float(values.mean()), len(values)))
    if not results:
        return f"not available (no valid {value_name} responses)"
    highest = max(mean for _, mean, _ in results)
    winners = [label for label, mean, _ in results if np.isclose(mean, highest)]
    details = "; ".join(
        f"Section {label}: {display_number(mean)} (n={count})"
        for label, mean, count in sorted(results, key=lambda item: str(item[0]))
    )
    return (
        f"Section {labels_text(winners)} ({display_number(highest)}); "
        f"all section averages: {details}"
    )


def make_answer_list(df):
    section = category_series(df[COLUMNS["section"]])
    drink = category_series(df[COLUMNS["drink"]])
    food = category_series(df[COLUMNS["food"]])
    language = category_series(df[COLUMNS["language"]])
    ai = category_series(df[COLUMNS["ai"]])
    team = category_series(df[COLUMNS["team"]])
    movie = category_series(df[COLUMNS["movie"]])
    singer = category_series(df[COLUMNS["singer"]])

    sleep = numeric_series(df[COLUMNS["sleep"]], 0, 24)
    screen = numeric_series(df[COLUMNS["screen"]], 0, 24)
    python_level = numeric_series(df[COLUMNS["python"]], 1, 5)
    git_level = numeric_series(df[COLUMNS["git"]], 1, 5)
    commute = numeric_series(df[COLUMNS["commute"]], 0, 600)
    music_minutes = df[COLUMNS["music_minutes"]].map(parse_music_minutes)

    normalized_ai = ai.str.casefold()
    ai_counts = normalized_ai.value_counts()
    ai_counts_by_response = {
        answer: int(ai_counts.get(answer.casefold(), 0))
        for answer in ("Yes", "Sometimes", "No")
    }

    answer1 = f"{len(df)} students submitted responses."

    section_counts = section.value_counts().sort_index()
    answer2 = (
        "; ".join(f"Section {name}: {count}" for name, count in section_counts.items())
        if not section_counts.empty
        else "no valid section responses"
    )
    highest_sections = (
        section_counts[section_counts == section_counts.max()].index.tolist()
        if not section_counts.empty
        else []
    )
    answer3 = (
        f"Section {labels_text(highest_sections)} "
        f"({int(section_counts.max())} responses)."
        if highest_sections
        else "not available (no valid section responses)"
    )
    answer4 = mean_text(sleep, "hours")
    answer5 = group_means(
        pd.DataFrame({"section": section, "sleep": sleep}),
        "section",
        "sleep",
        "sleep",
    )
    answer6 = mean_text(screen, "hours per day")
    answer7 = correlation_text(sleep, screen, "sleep", "screen time")

    paired_sleep_screen = pd.concat([sleep, screen], axis=1).dropna()
    screen_sleep_corr = (
        paired_sleep_screen.iloc[:, 0].corr(paired_sleep_screen.iloc[:, 1])
        if len(paired_sleep_screen) >= 2
        else np.nan
    )
    if pd.isna(screen_sleep_corr):
        answer8 = "not enough valid paired data to determine the trend."
    elif screen_sleep_corr < 0:
        answer8 = (
            "Yes, the observed association is negative: higher screen time tends "
            f"to coincide with less sleep (r={screen_sleep_corr:.3f}; "
            f"n={len(paired_sleep_screen)} paired responses). This is not causal evidence."
        )
    elif screen_sleep_corr > 0:
        answer8 = (
            "No. In these responses, screen time and sleep have a positive "
            f"association (r={screen_sleep_corr:.3f}; "
            f"n={len(paired_sleep_screen)}); this is not causal evidence."
        )
    else:
        answer8 = f"No linear association is observed (r=0.000; n={len(paired_sleep_screen)})."

    food_winners, food_max = top_labels(food)
    answer9 = (
        f"{labels_text(food_winners)} ({food_max} responses)."
        if food_winners
        else "not available (no valid food responses)"
    )

    drink_counts = drink.str.casefold().value_counts()
    drink_display = {
        str(value).casefold(): str(value)
        for value in drink.dropna().drop_duplicates().tolist()
    }
    answer10 = "; ".join(
        f"{drink_display.get(option.casefold(), option)}: "
        f"{int(drink_counts.get(option.casefold(), 0))}"
        for option in ("Chai", "Coffee", "Neither")
    )

    per_section_food = []
    section_food = pd.DataFrame({"section": section, "food": food}).dropna()
    for label, group in section_food.groupby("section", sort=True):
        winners, count = top_labels(group["food"])
        per_section_food.append(
            f"Section {label}: {labels_text(winners)} ({count})"
        )
    answer11 = "; ".join(per_section_food) if per_section_food else "no valid responses"

    language_winners, language_count = top_labels(language)
    answer12 = (
        f"{labels_text(language_winners)} ({language_count} responses)."
        if language_winners
        else "not available (no valid responses)"
    )
    answer13 = mean_text(python_level, "on the 1-5 scale")

    yes_count = ai_counts_by_response["Yes"]
    sometimes_count = ai_counts_by_response["Sometimes"]
    answer14 = (
        f"{yes_count} answered Yes and {sometimes_count} answered Sometimes "
        f"({yes_count + sometimes_count} reporting at least occasional use)."
    )
    answer15 = "; ".join(
        f"{name}: {count}" for name, count in ai_counts_by_response.items()
    ) + f"; blank/other: {int(ai.isna().sum() + (~normalized_ai.isin(['yes', 'sometimes', 'no']) & normalized_ai.notna()).sum())}"
    answer16 = mean_text(git_level, "on the 1-5 scale")
    answer17 = correlation_text(python_level, git_level, "Python comfort", "Git familiarity")

    team_winners, team_count = top_labels(team)
    answer18 = (
        f"{labels_text(team_winners)} ({team_count} responses)."
        if team_winners
        else "not available (no valid responses)"
    )
    movie_winners, movie_count = top_labels(movie)
    answer19 = (
        f"{labels_text(movie_winners)} ({movie_count} mentions, ignoring capitalization)."
        if movie_winners
        else "not available (no valid responses)"
    )
    singer_winners, singer_count = top_labels(singer)
    answer20 = (
        f"{labels_text(singer_winners)} ({singer_count} mentions, ignoring capitalization)."
        if singer_winners
        else "not available (no valid responses)"
    )

    platform_counts = {}
    platform_display = {}
    for response in category_series(df[COLUMNS["music_platform"]]).dropna():
        for platform in response.split(";"):
            platform = platform.strip()
            if platform:
                key = platform.casefold()
                platform_counts[key] = platform_counts.get(key, 0) + 1
                platform_display.setdefault(key, platform)
    if platform_counts:
        maximum = max(platform_counts.values())
        platforms = [
            platform_display[key]
            for key, count in platform_counts.items()
            if count == maximum
        ]
        answer21 = (
            f"{labels_text(platforms)} ({maximum} mentions; multi-platform "
            "responses count once for each platform named)."
        )
    else:
        answer21 = "not available (no valid responses)"
    answer22 = mean_text(music_minutes, "minutes")

    answer23 = mean_text(commute, "minutes")
    answer24 = group_means(
        pd.DataFrame({"section": section, "commute": commute}),
        "section",
        "commute",
        "commute",
    )
    answer25 = correlation_text(commute, sleep, "commute", "sleep")
    answer26 = group_means(
        pd.DataFrame({"section": section, "screen": screen}),
        "section",
        "screen",
        "screen time",
    )
    answer27 = group_means(
        pd.DataFrame({"section": section, "python": python_level}),
        "section",
        "python",
        "Python comfort",
    )

    ai_python = pd.DataFrame({"ai": normalized_ai, "python": python_level})
    ai_python = ai_python[ai_python["ai"].isin(["yes", "sometimes", "no"])]
    ai_group_means = ai_python.groupby("ai")["python"].agg(["mean", "count"])
    ai_group_text = "; ".join(
        f"{label.title()}: {display_number(row['mean'])} (n={int(row['count'])})"
        for label, row in ai_group_means.sort_index().iterrows()
    )
    if "no" in ai_group_means.index and any(
        label in ai_group_means.index for label in ("yes", "sometimes")
    ):
        user_groups = ai_python[ai_python["ai"].isin(["yes", "sometimes"])]["python"]
        nonuser_group = ai_python[ai_python["ai"] == "no"]["python"]
        if not user_groups.empty and not nonuser_group.empty:
            if user_groups.mean() > nonuser_group.mean():
                conclusion = "Yes, the Yes/Sometimes group average is higher than the No group."
            elif user_groups.mean() < nonuser_group.mean():
                conclusion = "No, the Yes/Sometimes group average is lower than the No group."
            else:
                conclusion = "The Yes/Sometimes and No group averages are equal."
        else:
            conclusion = "not enough comparable Yes/Sometimes and No responses."
    else:
        conclusion = "not enough comparable Yes/Sometimes and No responses."
    answer28 = f"{conclusion} Group averages: {ai_group_text or 'not available'} (1-5 scale)."

    food_screen = pd.DataFrame({"food": food, "screen": screen}).dropna()
    food_screen_means = food_screen.groupby("food")["screen"].mean()
    if food_screen_means.empty:
        answer29 = "not available (no valid food and screen-time pairs)"
    else:
        highest_mean = food_screen_means.max()
        winners = food_screen_means[
            np.isclose(food_screen_means, highest_mean)
        ].index.tolist()
        counts = food_screen.groupby("food")["screen"].count()
        answer29 = (
            f"{labels_text(winners)} ({display_number(highest_mean)} hours/day; "
            + ", ".join(
                f"{label} n={int(counts.loc[label])}" for label in winners
            )
            + ")."
        )

    insights = [
        f"Most responses came from Section {labels_text(highest_sections)}."
        if highest_sections
        else "Section comparison is unavailable.",
        f"{labels_text(food_winners)} was the leading food preference."
        if food_winners
        else "Food preference comparison is unavailable.",
        (
            f"Sleep and screen time had a {('negative' if screen_sleep_corr < 0 else 'positive' if screen_sleep_corr > 0 else 'zero')} "
            f"linear association (r={screen_sleep_corr:.3f})."
            if pd.notna(screen_sleep_corr)
            else "Sleep/screen-time association is unavailable."
        ),
        "Python comfort and Git familiarity: "
        + correlation_text(python_level, git_level, "Python comfort", "Git familiarity")
        + ".",
        f"Music platform leaders: {answer21[:-1]}."
        if platform_counts
        else "Music platform comparison is unavailable.",
    ]
    answer30 = " ".join(insights)

    return [
        answer1,
        answer2,
        answer3,
        answer4,
        answer5,
        answer6,
        answer7,
        answer8,
        answer9,
        answer10,
        answer11,
        answer12,
        answer13,
        answer14,
        answer15,
        answer16,
        answer17,
        answer18,
        answer19,
        answer20,
        answer21,
        answer22,
        answer23,
        answer24,
        answer25,
        answer26,
        answer27,
        answer28,
        answer29,
        answer30,
    ]


def main():
    parser = argparse.ArgumentParser(
        description="Calculate and print answers to 30 questions about the class survey."
    )
    parser.add_argument(
        "csv_file",
        nargs="?",
        type=Path,
        default=Path(__file__).with_name("Class survey.csv"),
        help="CSV file to analyze (defaults to Class survey.csv beside this script)",
    )
    args = parser.parse_args()

    try:
        df = pd.read_csv(args.csv_file)
    except (OSError, pd.errors.ParserError, UnicodeError) as error:
        print(f"Error reading CSV file '{args.csv_file}': {error}", file=sys.stderr)
        return 1

    missing_columns = [column for column in COLUMNS.values() if column not in df.columns]
    if missing_columns:
        print(
            "Error: the CSV is missing required column(s): "
            + ", ".join(missing_columns),
            file=sys.stderr,
        )
        return 1

    answers = make_answer_list(df)
    for number, answer in enumerate(answers, start=1):
        print(f"{number}. {answer}")
    print(
        "\nData handling: blank and nonnumeric values are excluded from the relevant "
        "calculations. Sleep and screen time are accepted from 0 to 24 hours; "
        "Python comfort and Git familiarity from 1 to 5; commute from 0 to 600 "
        "minutes. Wrapped entries are converted to minutes when numeric or "
        "explicitly stated in hours/minutes. Correlations describe association, "
        "not causation."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
