#!/usr/bin/env bash
# End-to-end self-cleaning Colab GPU training runner for Gemma Decide EXP-003.
# Provisions best available GPU (H100 -> G4 -> A100) -> streams bundle over SSH ->
# installs deps -> trains -> downloads checkpoint over SSH -> stops VM.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
BUNDLE="${REPO_DIR}/gemma_decide_h100_bundle.tar.gz"
CKPT_OUT="${REPO_DIR}/checkpoints/gemma_decide_v1_ckpt.tar.gz"
SESSION="gemma-decide"
SSH_KEY="${HOME}/.ssh/colab_ed25519"

mkdir -p "${REPO_DIR}/checkpoints" "${HOME}/.ssh"
if [[ ! -f "${SSH_KEY}" ]]; then
  ssh-keygen -t ed25519 -N "" -f "${SSH_KEY}" -C "gemma-decide-colab" >/dev/null
fi

cleanup() {
  echo "[local] Ensuring Colab session '${SESSION}' is stopped..."
  colab stop -s "${SESSION}" || true
}
trap cleanup EXIT

echo "[local] 1/5 Provisioning best available Colab GPU (H100 -> G4 -> A100)..."
ALLOCATED=""
for GPU in H100 G4 A100; do
  echo "[local] Trying --gpu ${GPU}..."
  if COLAB_CLI_ASSIGN_RETRIES=0 colab new -s "${SESSION}" --gpu "${GPU}"; then
    ALLOCATED="${GPU}"
    break
  fi
  echo "[local] ${GPU} unavailable, trying next..."
done

if [[ -z "${ALLOCATED}" ]]; then
  echo "[local] ERROR: Could not allocate H100, G4, or A100." >&2
  exit 1
fi
echo "[local] Allocated GPU tier: ${ALLOCATED}"

echo "[local] 2/5 Streaming ${BUNDLE} directly into /content/gemma-decide over SSH..."
colab ssh -s "${SESSION}" -i "${SSH_KEY}" -- \
  'mkdir -p /content/gemma-decide && tar -xzf - -C /content/gemma-decide' < "${BUNDLE}"

echo "[local] 3/5 Installing dependencies on ${ALLOCATED}..."
colab ssh -s "${SESSION}" -i "${SSH_KEY}" -- \
  'uv pip install --system --quiet "transformers>=5.5.0" "peft>=0.14.0" "accelerate>=1.4.0" "safetensors>=0.5.0" "pydantic>=2.10.0" "datasets>=3.2.0" "rich>=13.9.0" "scipy>=1.14.0" "tqdm>=4.67.0" "torchvision" || pip install -q "transformers>=5.5.0" "peft>=0.14.0" "accelerate>=1.4.0" "safetensors>=0.5.0" "pydantic>=2.10.0" "datasets>=3.2.0" "rich>=13.9.0" "scipy>=1.14.0" "tqdm>=4.67.0" "torchvision"' </dev/null

echo "[local] 4/5 Running EXP-003 training on ${ALLOCATED}..."
colab ssh -s "${SESSION}" -i "${SSH_KEY}" -- \
  'python3 -u /content/gemma-decide/scripts/h100_remote_train.py' </dev/null

echo "[local] 5/5 Streaming trained checkpoint back -> ${CKPT_OUT}..."
colab ssh -s "${SESSION}" -i "${SSH_KEY}" -- \
  'cat /content/gemma_decide_v1_ckpt.tar.gz' </dev/null > "${CKPT_OUT}"

echo "[local] Extracting checkpoint into ${REPO_DIR}/checkpoints/..."
tar -xzf "${CKPT_OUT}" -C "${REPO_DIR}/checkpoints/"
ls -lh "${REPO_DIR}/checkpoints/gemma_decide_v1"
echo "[local] EXP-003 pipeline complete!"
