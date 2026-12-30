#!/bin/bash
# Remove what the example scripts generate, keeping the inputs (data/) and
# the figures: the run folder (ic_input.txt, inertia integrals, output_*/)
# and Python caches.  Pass --all to delete the figures as well.

cd "$(dirname "$0")" || exit 1
rm -rf run/ __pycache__/
if [ "$1" == "--all" ]; then
    rm -rf figures/
fi
