#!/bin/bash
set -eu
pcm=${pcm:-$HOME/code/PointCloudMaterials}
d=${d:-$HOME/.local/share/miniforge3/envs/pointnet-torch214}
cu=$pcm/.venv/lib/python3.12/site-packages/nvidia/cu13
lmp=$d/lib/python3.12/site-packages/lammps
g++ -O3 -std=c++17 -fPIC -shared tools/liquid/bridge.cpp -I"$cu/include" -I"$lmp/include" -L"$lmp" -L"$cu/lib" -Wl,-rpath,"$lmp:$cu/lib" -llammps -lcuda -l:libnvrtc.so.13 -o bridge.so
