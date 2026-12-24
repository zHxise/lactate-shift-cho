"""lactateshift: detection and early prediction of the lactate shift.

Modules:
    detect    shift detection in a lactate series
    features  variables from an early window
    datasets  synthetic cultures with a known shift
    validate  permutation, leave-one-group-out and out-of-fold SHAP
    qc        isolated low points

Developed by Arturo Rodriguez.
"""

from .detect import ShiftResult, detect_shift, detect_shift_batch, regularize, smooth
from .features import early_window_features, slope
from .datasets import make_culture, make_synthetic_cultures
from .qc import isolated_low_points

__version__ = "0.1.0"
__author__ = "Arturo Rodriguez"
__all__ = [
    "ShiftResult", "detect_shift", "detect_shift_batch", "regularize", "smooth",
    "early_window_features", "slope",
    "make_culture", "make_synthetic_cultures",
    "isolated_low_points",
]
