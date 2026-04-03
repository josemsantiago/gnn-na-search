#!/usr/bin/env python3
"""
NAS-Bench-301 Setup Script.

Fixes ConfigSpace 1.x compatibility issues with the nasbench301 package.
The nasbench301 package was built for ConfigSpace 0.4.x which serialized
NormalFloatHyperparameter without 'lower'/'upper' bounds. ConfigSpace 1.x
requires these bounds. This script:

1. Downloads v1.0 surrogate models (if not present)
2. Fixes the configspace.json in the installed package
3. Patches utils.py to skip HP replacement (no longer needed after fix)

Run this ONCE after installing nasbench301:
    python scripts/setup_nb301.py

Author: Jose Santiago Echevarria
"""

import json
import os
import sys
import glob


def fix_nb301_configspace():
    """Fix ConfigSpace 1.x compatibility in nasbench301 package."""
    try:
        import nasbench301
    except ImportError:
        print("nasbench301 not installed. Run: pip install nasbench301")
        return False

    pkg_dir = os.path.dirname(nasbench301.__file__)
    cs_path = os.path.join(pkg_dir, "configspace.json")

    if not os.path.exists(cs_path):
        print(f"configspace.json not found at {cs_path}")
        return False

    # Fix 1: Update hyperparameter types and bounds
    with open(cs_path) as f:
        data = json.load(f)

    conversions = {
        "NetworkSelectorDatasetInfo:darts:layers": {
            "type": "uniform_int", "lower": 1, "upper": 100,
            "default": 20, "log": False,
        },
        "SimpleLearningrateSchedulerSelector:cosine_annealing:T_max": {
            "type": "uniform_int", "lower": 1, "upper": 10000,
            "default": 200, "log": False,
        },
        "NetworkSelectorDatasetInfo:darts:init_channels": {
            "type": "uniform_int", "lower": 1, "upper": 128,
            "default": 36, "log": False,
        },
        "SimpleLearningrateSchedulerSelector:cosine_annealing:eta_min": {
            "type": "uniform_float", "lower": 0.0, "upper": 1.0,
            "default": 0.001, "log": False,
        },
    }

    fixed = 0
    for hp in data.get("hyperparameters", []):
        if not isinstance(hp, dict):
            continue

        name = hp.get("name", "")

        # Convert Constants to proper types (these were originally replaced at runtime)
        if name in conversions:
            new_vals = conversions[name]
            hp.clear()
            hp["name"] = name
            hp.update(new_vals)
            fixed += 1

        # Fix NormalFloat HPs with log scale needing positive lower bound
        if hp.get("type") == "normal_float" and hp.get("log", False):
            mu = hp.get("mu", 0.01)
            hp["lower"] = max(hp.get("lower", 0), mu / 1000, 1e-10)
            hp["upper"] = max(hp.get("upper", 1), mu * 1000)

        # Remove bounds from types that don't accept them
        if hp.get("type") in ("constant", "categorical", "ordinal"):
            hp.pop("lower", None)
            hp.pop("upper", None)

    with open(cs_path, "w") as f:
        json.dump(data, f, indent=2)

    print(f"Fixed {fixed} HP types in configspace.json")

    # Fix 2: Patch utils.py to skip HP replacement (no longer needed)
    utils_path = os.path.join(pkg_dir, "surrogate_models", "utils.py")
    if os.path.exists(utils_path):
        with open(utils_path) as f:
            content = f.read()

        replacements = [
            ("config_space._hyperparameters.pop(", "pass  # "),
            ("config_space.add_hyperparameters([num_layers, t_max, init_channels, eta_min_cosine])",
             "pass  # HP re-add skipped (ConfigSpace 1.x compat)"),
        ]

        for old, new in replacements:
            content = content.replace(old, new)

        with open(utils_path, "w") as f:
            f.write(content)

        print("Patched utils.py for ConfigSpace 1.x compatibility")

    return True


def download_models(version="1.0"):
    """Download NAS-Bench-301 surrogate models."""
    try:
        from nasbench301 import download_models as nb_download
        target_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "data", "raw",
        )
        os.makedirs(target_dir, exist_ok=True)
        nb_download(version, download_dir=target_dir)
        print(f"Models downloaded to {target_dir}")
        return True
    except Exception as e:
        print(f"Download failed: {e}")
        return False


if __name__ == "__main__":
    print("=== NAS-Bench-301 Setup ===\n")

    # Step 1: Fix ConfigSpace compatibility
    if fix_nb301_configspace():
        print("\nConfigSpace fix: OK")
    else:
        print("\nConfigSpace fix: FAILED")
        sys.exit(1)

    # Step 2: Check if models exist
    model_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "data", "raw", "nb301",
    )
    if os.path.exists(model_dir) and os.listdir(model_dir):
        print(f"\nModels already at {model_dir}")
    else:
        print("\nDownloading v1.0 models...")
        download_models("1.0")

    # Step 3: Verify
    try:
        os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"
        import nasbench301 as nb
        gin_dir = os.path.join(model_dir, "gnn_gin_v1.0")
        if os.path.exists(gin_dir):
            model = nb.load_ensemble(gin_dir)
            print("\nVerification: NB-301 surrogate loads OK")
        else:
            print(f"\nGIN model dir not found at {gin_dir}")
    except Exception as e:
        print(f"\nVerification failed: {e}")

    print("\n=== Setup complete ===")
