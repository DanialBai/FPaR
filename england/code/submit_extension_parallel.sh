#!/bin/bash -l
# Process 296 authorities with 12 workers on the interactive CPU partition.
set -euo pipefail
exec bash "$(dirname "$0")/submit_extension.sh" --parallel
