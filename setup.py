"""
FORGE: Factorized Operation-aware Regime-adaptive Graph Encoding

A self-tuning graph neural network framework for neural architecture
performance prediction with adaptive pair-conditioned gating grounded
in Wiener/Tikhonov shrinkage estimation.

Author: Jose Santiago Echevarria
"""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

# Core dependencies only (pip-installable).
# NAS benchmark readers (nasbench, TransNAS) require separate installation
# from GitHub — see README.md for instructions.
install_requires = [
    "torch>=2.0.0",
    "torch-geometric>=2.3.0",
    "torch-scatter>=2.1.0",
    "torch-sparse>=0.6.0",
    "torch-cluster>=1.6.0",
    "numpy>=1.24.0",
    "scipy>=1.10.0",
    "scikit-learn>=1.2.0",
    "networkx>=3.0",
    "xgboost>=1.7.0",
    "matplotlib>=3.7.0",
    "seaborn>=0.12.0",
    "tqdm>=4.65.0",
    "pyyaml>=6.0",
    "hydra-core>=1.3.0",
    "omegaconf>=2.3.0",
]

setup(
    name="forge-nas",
    version="2.1.0",
    author="Jose Santiago Echevarria",
    description=(
        "FORGE: Adaptive Factorized Operation Interaction for "
        "Neural Architecture Performance Prediction"
    ),
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/josemsantiago/gnn-na-search",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
    ],
    python_requires=">=3.8",
    install_requires=install_requires,
    extras_require={
        "benchmarks": [
            "tensorflow>=2.10.0",
            "nats-bench>=1.8",
            "nasbench301>=0.3",
            "ConfigSpace>=0.6.0",
            "pathvalidate>=2.5.0",
            "IPython>=8.0.0",
            "lightgbm>=3.3.0",
        ],
        "dev": [
            "pytest>=7.3.0",
            "pytest-cov>=4.1.0",
        ],
    },
)
