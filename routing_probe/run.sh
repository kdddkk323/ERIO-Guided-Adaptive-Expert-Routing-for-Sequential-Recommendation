#!/bin/bash
cd "$(dirname "$0")"
source /home/cy/miniconda3/etc/profile.d/conda.sh 2>/dev/null || true
conda activate ocrautoscore 2>/dev/null || true
{
  python -V
  echo "PLATFORM=$(uname -s)-$(uname -m)"
  python -m pip freeze | grep -iE '^(torch|torchvision|numpy)=|^nvidia-cu' || true
} > env.txt 2>&1 || true
python probe_routing.py > run_output.txt 2>&1
rc=$?
echo $rc > exit_code
exit $rc
