# Run from the repository root: `source setup_llava.sh` or `bash setup_llava.sh`.
# Python 3.11: the pinned torch (2.0.1 / 2.1.2) has no wheels for Python 3.12.
conda create -n OCPruner python=3.11 -y
# Makes `conda activate` work when this file is run with `bash` instead of `source`.
eval "$(conda shell.bash hook)"
conda activate OCPruner
cd lmms-eval
pip install av==14.4.0
pip install sentencepiece
pip install loguru
pip install --no-deps -U -e .
cd ../LLaVA
pip install --no-deps -U -e .
pip install openpyxl==3.1.5 qwen_vl_utils
cd ../lmms-eval/miscs
pip install -r llava_repr_requirements.txt
pip install calflops
