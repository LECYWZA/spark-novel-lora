#!/bin/bash
# Collect rank1..3 LoRA checkpoints from the worker nodes onto node 0.
#   usage: bash trainer/collect_ckpts.sh /work/ckpt/pilot
# The checkpoint directory is the same path on every node (config ckpt_dir).
set -euo pipefail
NODES=(${NODES:-node1 node2 node3 node4})
SSH_USER=${SSH_USER:-root}
SSH_OPTS=${SSH_OPTS:-"-o BatchMode=yes -o ConnectTimeout=10"}
CKPT=${1:?usage: collect_ckpts.sh <ckpt-dir>}
for r in 1 2 3; do
  h=${NODES[$r]}
  mkdir -p "$CKPT/rank$r"
  scp -q $SSH_OPTS "$SSH_USER@$h:$CKPT/rank$r/latest.pt" "$CKPT/rank$r/latest.pt"
  echo "collected rank$r from $h"
done
