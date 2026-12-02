"""corrlib: regime-aware forecasting of next-month realized correlation matrices (spec v3)."""
from .assembly import matrices, nearest_correlation, project_predictions, to_matrix
from .evaluation import frobenius_loss, relative_r2, report, write_corrforecast_predictions
from .grouping import ModelTree, Partition
from .inputs import InputError, Panel, RollingConfig, Window, from_corrforecast, validate_inputs
from .models import HARModel, LocalLinearTree
from .models.tree_leg import TreeLeg
from .penalty import Penalty, cross_leaf_variance
from .pipeline import CorrelationForecaster
from .regime import RegimeModel, forward_filter, month_states
from .search import Config, GridSearch, RollingRunner, SearchResult, SearchSpace, ablation_table
from .significance import clark_west, coefficient_tests, diebold_mariano, leaf_equality_test

__version__ = "0.3.0"
