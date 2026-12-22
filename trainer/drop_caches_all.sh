#!/bin/bash
# Flush the host page cache on all nodes (run between phases, not mid-step).
# Required on unified-memory systems: the OS page cache competes with GPU
# allocations for the same physical memory. Needs root.
NODES=(${NODES:-node1 node2 node3 node4})
SSH_USER=${SSH_USER:-root}
SSH_OPTS=${SSH_OPTS:-"-o BatchMode=yes -o ConnectTimeout=8"}
LOCAL_HOST=$(hostname -s)
for h in "${NODES[@]}"; do
  if [ "$h" = "$LOCAL_HOST" ]; then
    sync; echo 3 > /proc/sys/vm/drop_caches 2>/dev/null || true
  else
    ssh -n $SSH_OPTS "$SSH_USER@$h" 'sync; echo 3 > /proc/sys/vm/drop_caches' >/dev/null 2>&1 || true
  fi
done
echo "[$(date +%T)] drop_caches flushed on ${#NODES[@]} nodes"
