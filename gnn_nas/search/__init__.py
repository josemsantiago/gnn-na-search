"""
Predictor-guided neural architecture search.

Provides search algorithms that use trained GNN predictors to guide
architecture selection, demonstrating that improved ranking quality
translates to finding better architectures in practice.

Author: Anonymous
"""

from gnn_nas.search.predictor_nas import PredictorGuidedSearch

__all__ = ["PredictorGuidedSearch"]
