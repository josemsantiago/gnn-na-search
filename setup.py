"""
GNN-based Neural Architecture Search
A research-grade implementation for predicting neural network performance using Graph Neural Networks.
"""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="gnn-nas",
    version="0.2.0",
    author="Jose Santiago Echevarria",
    description="Neural Architecture Search using Graph Neural Networks with Topological and Spectral Features",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/josemsantiago/gnn-na-search",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    extras_require={
        "dev": [
            "pytest>=7.3.0",
            "black>=23.0.0",
            "flake8>=6.0.0",
            "mypy>=1.2.0",
        ],
    },
)
