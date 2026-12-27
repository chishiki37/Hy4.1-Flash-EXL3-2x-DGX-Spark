#!/bin/bash
# Run once per fresh, dedicated /lab workspace inside the development container.
set -euo pipefail
cd /lab
test -r /model/ngram_embedding.safetensors
test ! -e view && test ! -e p12ex || { echo 'Use a fresh workspace'; exit 1; }
printf '%s  dfly.safetensors\n' 0017e72ef2670e5b4ac205c8d5538b6ee4c6bd1ae5e94fc5c83c0fb61197e172 | sha256sum -c -
python3 hy41-spark/view.py
cp -r hy41-spark/packed12 .
git clone https://github.com/turboderp-org/exllamav3.git p12ex
git -C p12ex checkout --detach a7c9ade2940f58281d77a556699ccb3c1bfe8454
python3 packed12/install.py /lab/p12ex
bash packed12/build.sh
cd p12ex
python3 -m pip install -r requirements.txt transformers==5.16.1
export CPATH="$(python3 -c 'import sysconfig;print(sysconfig.get_path("purelib"))')/nvidia/cu13/include:${CPATH:-}"
TORCH_CUDA_ARCH_LIST=12.1a MAX_JOBS=${MAX_JOBS:-12} python3 setup.py build_ext --inplace
PYTHONPATH=/lab/packed12:/lab/p12ex python3 /lab/packed12/actual.py
