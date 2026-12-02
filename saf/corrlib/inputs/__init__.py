"""Inputs: corrforecast loader, the pair panel, rolling windows, purge and inner folds."""
from .loader import from_corrforecast, windows_from_splits
from .panel import Panel, validate_inputs
from .windows import (InnerFold, InputError, LabelIntervals, RollingConfig, Window, assert_walk_forward,
                      assess_windows, block_months, calendar_labels, inner_folds, make_windows,
                      purge_months)

__all__ = ["from_corrforecast", "windows_from_splits", "Panel", "validate_inputs", "InnerFold",
           "InputError", "LabelIntervals", "RollingConfig", "Window", "assert_walk_forward",
           "assess_windows", "block_months", "calendar_labels", "inner_folds", "make_windows",
           "purge_months"]
