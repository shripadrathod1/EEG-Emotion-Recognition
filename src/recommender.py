"""
recommender.py
--------------
Emotion-aware music recommendation logic based on EEG valence prediction,
user energy preference, and goal (match current mood vs improve mood).
"""

from pathlib import Path
from typing import Union, Tuple
import pandas as pd


def recommend(
    valence_state: str,
    energy_pref: str,
    goal: str,
    catalog: Union[pd.DataFrame, str, Path],
    n: int = 5,
    return_message: bool = False,
) -> Union[pd.DataFrame, Tuple[pd.DataFrame, str]]:
    """
    Recommend music tracks based on emotion valence state, energy preference, and goal.

    Parameters
    ----------
    valence_state : {"negative", "positive", "uncertain"}
        Predicted or stated valence state.
    energy_pref : {"calm", "medium", "energetic"}
        Desired music energy level.
    goal : {"match", "improve"}
        Whether to match current valence state or improve toward positive mood.
    catalog : pd.DataFrame or str or Path
        Track catalog containing ['track', 'artist', 'genre', 'tempo_bpm', 'energy', 'valence'].
    n : int, default=5
        Maximum number of recommendations to return.
    return_message : bool, default=False
        If True, returns a tuple (DataFrame, message). If False, returns DataFrame with
        the message attached to `df.attrs['message']`.

    Returns
    -------
    pd.DataFrame or tuple of (pd.DataFrame, str)
        Recommended tracks subset.
    """
    if isinstance(catalog, (str, Path)):
        df = pd.read_csv(catalog)
    else:
        df = catalog.copy()

    state = str(valence_state).strip().lower()
    energy = str(energy_pref).strip().lower()
    g = str(goal).strip().lower()

    # Energy preference filter ranges
    energy_ranges = {
        "calm": (0.0, 0.45),
        "medium": (0.35, 0.75),
        "energetic": (0.65, 1.0),
    }
    e_low, e_high = energy_ranges.get(energy, (0.0, 1.0))

    message = ""

    # Rule 1: Uncertain state -> neutral options (valence 0.4 - 0.6) and prompt message
    if state == "uncertain":
        message = (
            "The model is uncertain about your current emotional state (|p - 0.5| < 0.05). "
            "Please state your current mood or adjust your preferences directly."
        )
        filtered = df[(df["valence"] >= 0.4) & (df["valence"] <= 0.6)]
        # Apply energy filter
        sub = filtered[(filtered["energy"] >= e_low) & (filtered["energy"] <= e_high)]
        if len(sub) >= n:
            filtered = sub
        elif len(sub) > 0:
            filtered = sub

    # Rule 2: Negative state
    elif state == "negative":
        if g == "match":
            # Match negative: valence < 0.4, with user energy preference
            filtered = df[df["valence"] < 0.4]
            sub = filtered[(filtered["energy"] >= e_low) & (filtered["energy"] <= e_high)]
            if len(sub) >= n:
                filtered = sub
            elif len(sub) > 0:
                filtered = sub
        else:  # improve
            # Improve negative: valence 0.55 - 0.8 and moderate energy (0.35 - 0.75)
            filtered = df[
                (df["valence"] >= 0.55)
                & (df["valence"] <= 0.80)
                & (df["energy"] >= 0.35)
                & (df["energy"] <= 0.75)
            ]

    # Rule 3: Positive state
    elif state == "positive":
        # Positive state: valence > 0.6, with user energy preference
        filtered = df[df["valence"] > 0.60]
        sub = filtered[(filtered["energy"] >= e_low) & (filtered["energy"] <= e_high)]
        if len(sub) >= n:
            filtered = sub
        elif len(sub) > 0:
            filtered = sub

    else:
        # Fallback for unrecognized state
        filtered = df

    # If no track matched, fallback to full catalog
    if filtered.empty:
        filtered = df

    # Pick top n recommendations (deterministic sampling or head)
    result = filtered.head(n).reset_index(drop=True)
    result.attrs["message"] = message

    if return_message:
        return result, message
    return result
