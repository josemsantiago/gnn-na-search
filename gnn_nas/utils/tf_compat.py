"""
TensorFlow compatibility patches for nasbench.

The nasbench library was written for TensorFlow 1.x and uses several
deprecated/removed classes. This module patches them for TF2 compatibility.
"""

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import tensorflow as tf


def patch_tensorflow_for_nasbench():
    """
    Patch TensorFlow 2.x to be compatible with nasbench library.

    This adds dummy classes for TF1 features that nasbench imports
    but doesn't actually use when just loading data.
    """

    class DummyClass:
        """Dummy class for TF1 compatibility."""
        pass

    class DummyException(Exception):
        """Dummy exception for TF1 compatibility."""
        pass

    # Patch missing tf.train classes
    if not hasattr(tf.train, 'SessionRunHook'):
        tf.train.SessionRunHook = DummyClass

    if not hasattr(tf.train, 'CheckpointSaverListener'):
        tf.train.CheckpointSaverListener = DummyClass

    if not hasattr(tf.train, 'NanLossDuringTrainingError'):
        tf.train.NanLossDuringTrainingError = DummyException

    if not hasattr(tf.train, 'SessionRunArgs'):
        tf.train.SessionRunArgs = DummyClass

    if not hasattr(tf.train, 'MonitoredSession'):
        tf.train.MonitoredSession = DummyClass

    # Patch tf.contrib if missing (common in TF2)
    if not hasattr(tf, 'contrib'):
        class DummyContrib:
            class slim:
                pass
            class training:
                pass
        tf.contrib = DummyContrib()


# Apply patches immediately when module is imported
patch_tensorflow_for_nasbench()
