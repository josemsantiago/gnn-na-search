#!/bin/bash
#
# NAS-Bench-101 Environment Setup
#
# This script sets required environment variables for NAS-Bench-101 compatibility
# with TensorFlow 2.x and modern protobuf versions.
#
# Usage:
#   source scripts/setup_nasbench_env.sh
#   python scripts/train_nasbench101.py --nasbench-path data/nasbench_full.tfrecord
#

# Use pure-Python protobuf implementation for compatibility with old .pb2 files
# This is slower but ensures compatibility without regenerating protobuf files
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python

echo "✓ NAS-Bench-101 environment configured"
echo "  - Protobuf: pure-Python implementation (compatible with TF2)"
echo ""
echo "Ready to train on real NAS-Bench-101 data!"
