#!/bin/bash
# Diagnostic: which Python/torch/diffusers does the arnold image provide?
set -x
M=/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent
RD=$M/tmp/output/$(date -u +%Y%m%d_%H%M%S)_imagegen_diag
mkdir -p "$RD"
L=$RD/diag.log
echo "hostname $(hostname)" > "$L"
nvidia-smi >> "$L" 2>&1
for py in python3 python3.10 python3.11 python3.12 /usr/bin/python3 /opt/conda/bin/python /usr/local/bin/python3 "$M/.venv/bin/python"; do
  echo "=== $py ===" >> "$L"
  command -v "$py" >> "$L" 2>&1
  "$py" -V >> "$L" 2>&1
  "$py" -c "import torch; print('torch', torch.__version__, torch.cuda.is_available())" >> "$L" 2>&1
  "$py" -c "import diffusers; print('diffusers', diffusers.__version__)" >> "$L" 2>&1
  "$py" -c "import transformers; print('transformers', transformers.__version__)" >> "$L" 2>&1
  "$py" -c "import PIL; print('PIL', PIL.__version__)" >> "$L" 2>&1
done
echo DONE >> "$L"
