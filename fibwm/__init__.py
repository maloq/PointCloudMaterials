"""Field, the spatial-field family of FIB-WM models."""

NAME = "Field"
VERSION = "4.2"

STEP_PS = 0.1


def timing(history, forecast, *, unit="ps"):
    if unit not in ("ps", "tau"):
        raise ValueError("Choose physical ps or reduced LJ tau")
    if history < 1 or forecast < 0:
        raise ValueError("Expected positive history and nonnegative forecast")
    # Same numeric integration step, separate clocks. No conversion between units.
    return {
        f"step_{unit}": 0.1,
        "history_fields": history,
        "history_raw_frames": history + 1,
        f"history_{unit}": history * 0.1,
        "forecast_steps": forecast,
        f"forecast_{unit}": forecast * 0.1,
    }
