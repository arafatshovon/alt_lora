#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
NOTEBOOK="$SCRIPT_DIR/sadad_peft_complete_metrics.ipynb"
VENV_DIR="$SCRIPT_DIR/.lora_venv"
PYTHON="$VENV_DIR/bin/python"
JUPYTER="$VENV_DIR/bin/jupyter"
KERNEL_NAME="lora-venv"
OUTPUT_BASENAME="${OUTPUT_BASENAME:-sadad_peft_complete_metrics.executed}"
LOG_FILE="${LOG_FILE:-$SCRIPT_DIR/lora_run.log}"

if [[ ! -f "$NOTEBOOK" ]]; then
    echo "Notebook not found: $NOTEBOOK" >&2
    exit 1
fi

if [[ ! -x "$PYTHON" ]]; then
    echo "Virtual environment Python not found: $PYTHON" >&2
    echo "Create .lora_venv in $SCRIPT_DIR first." >&2
    exit 1
fi

if [[ ! -x "$JUPYTER" ]] || ! "$PYTHON" -c 'import nbconvert, ipykernel' >/dev/null 2>&1; then
    echo "nbconvert and ipykernel must be installed in .lora_venv." >&2
    echo "Run: $PYTHON -m pip install nbconvert ipykernel" >&2
    exit 1
fi

# Keep the notebook's cwd-based paths rooted at the repository directory.
cd "$SCRIPT_DIR"

# Register this venv's kernel so nbconvert executes with its installed packages.
"$PYTHON" -m ipykernel install --sys-prefix \
    --name "$KERNEL_NAME" \
    --display-name "Python (LoRA venv)" >/dev/null

# Read the token once for this run. An already-exported HF_TOKEN is reused.
TOKEN_SET_BY_SCRIPT=0
if [[ -z "${HF_TOKEN:-}" ]]; then
    read -r -s -p "Hugging Face token (leave blank for public downloads): " HF_TOKEN
    printf '\n'
    export HF_TOKEN
    TOKEN_SET_BY_SCRIPT=1
fi
cleanup_token() {
    if [[ "$TOKEN_SET_BY_SCRIPT" -eq 1 ]]; then
        unset HF_TOKEN
    fi
}
trap cleanup_token EXIT

echo "Executing: $NOTEBOOK"
echo "Kernel: $KERNEL_NAME"
echo "Log: $LOG_FILE"

"$JUPYTER" nbconvert \
    --to notebook \
    --execute "$NOTEBOOK" \
    --ExecutePreprocessor.kernel_name="$KERNEL_NAME" \
    --ExecutePreprocessor.timeout=-1 \
    --output "$OUTPUT_BASENAME" \
    2>&1 | tee "$LOG_FILE"
