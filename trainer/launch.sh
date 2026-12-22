#!/bin/bash
# Launch the 4-node pipeline from node 0 (the first entry of $NODES).
#
#   [NODES="node1 node2 node3 node4"] [WORKDIR=...] [MODEL_HOST_DIR=/data/models] \
#     [IMG=your-image:latest] bash trainer/launch.sh <prefix|suffix> <config-in-container> <tag> [image]
#
# - NODES[0] is this machine (rank 0); NODES[1..3] are reached over SSH.
# - WORKDIR is mounted at /work and MODEL_HOST_DIR at /models inside the container.
# - The config passed as <config-in-container> is a path inside the container,
#   e.g. /work/trainer/configs/example_pilot.json.
# - Logs go to $LOGDIR/<tag>_rank{0..3}.log.
# - Containers are named v41-<tag>-r<rank>; only those are cleaned up.
# - A memguard aborts the run if any node's MemAvailable drops below $MEMGUARD_MB
#   (default 1500 MB) to avoid a kernel OOM kill. Set MEMGUARD_MB=0 to disable.
set -u
MODE=${1:?usage: launch.sh <prefix|suffix> <config> <tag> [image]}
CFG=${2:?usage: launch.sh <prefix|suffix> <config> <tag> [image]}
TAG=${3:?usage: launch.sh <prefix|suffix> <config> <tag> [image]}
IMG=${4:-${IMG:-your-training-image:latest}}
NODES=(${NODES:-node1 node2 node3 node4})
WORKDIR=${WORKDIR:-$(cd "$(dirname "$0")/.." && pwd)}
MODEL_HOST_DIR=${MODEL_HOST_DIR:-/data/models}
LOGDIR=${LOGDIR:-$WORKDIR/logs}
MAXSECS=${MAXSECS:-7200}
MEMGUARD_MB=${MEMGUARD_MB:-1500}
MEMGUARD_INTERVAL=${MEMGUARD_INTERVAL:-5}
SSH_USER=${SSH_USER:-root}
SSH_OPTS=${SSH_OPTS:-"-o BatchMode=yes -o StrictHostKeyChecking=no -o ConnectTimeout=10"}
NAME_PREFIX="v41-${TAG}-r"
mkdir -p "$LOGDIR"

# Optional env knobs forwarded to the container.
EXTRA_ENV=""
for v in V41_READ_CLONE V41_LOAD_LOG V41_EXPERT_CHUNK V41_EXPERT_LOG V41_CLOSE_SHARDS \
         V41_WATCHDOG_SECS V41_SAFE_OPEN_BACKEND V41_PREWARM V41_PREFIX_INFLIGHT \
         V41_LD_PRELOAD V41_LD_LIBRARY_PATH; do
  val="${!v:-}"
  if [ -n "$val" ]; then EXTRA_ENV="$EXTRA_ENV -e $v=$val"; fi
done
[ -n "${V41_READ_CLONE:-}" ] || EXTRA_ENV="$EXTRA_ENV -e V41_READ_CLONE=0"
[ -n "${V41_EXPERT_CHUNK:-}" ] || EXTRA_ENV="$EXTRA_ENV -e V41_EXPERT_CHUNK=16"
[ -n "${V41_WATCHDOG_SECS:-}" ] || EXTRA_ENV="$EXTRA_ENV -e V41_WATCHDOG_SECS=300"
[ -n "${V41_SAFE_OPEN_BACKEND:-}" ] || EXTRA_ENV="$EXTRA_ENV -e V41_SAFE_OPEN_BACKEND=pread"
if [ -n "${V41_LD_LIBRARY_PATH:-}" ]; then EXTRA_ENV="$EXTRA_ENV -e LD_LIBRARY_PATH=$V41_LD_LIBRARY_PATH"; fi
if [ -n "${V41_LD_PRELOAD:-}" ]; then EXTRA_ENV="$EXTRA_ENV -e LD_PRELOAD=$V41_LD_PRELOAD"; fi

DOCKER_ARGS="--rm --gpus all --network host --ipc host --shm-size 16g \
 --cap-add=IPC_LOCK --ulimit=memlock=-1:-1 --ulimit=stack=67108864 \
 --security-opt seccomp=unconfined --security-opt label=disable \
 -v $WORKDIR:/work -v $MODEL_HOST_DIR:/models:ro \
 -e PYTHONPATH=${CONTAINER_PYTHONPATH:-/work/pydeps} \
 -e TRANSFORMERS_OFFLINE=1 -e HF_HUB_OFFLINE=1 -e PYTHONUNBUFFERED=1 \
 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e TOKENIZERS_PARALLELISM=false $EXTRA_ENV ${DOCKER_EXTRA_ARGS:-}"

clean_tag() {
  local h=$1
  if [ "$h" = "${NODES[0]}" ]; then
    ids=$(docker ps -aq --filter "name=^/${NAME_PREFIX}" 2>/dev/null)
    [ -n "$ids" ] && docker rm -f $ids >/dev/null 2>&1
  else
    ssh $SSH_OPTS "$SSH_USER@$h" "ids=\$(docker ps -aq --filter 'name=^/${NAME_PREFIX}' 2>/dev/null); [ -n \"\$ids\" ] && docker rm -f \$ids >/dev/null 2>&1; true" >/dev/null 2>&1
  fi
}

memguard() {
  while :; do
    sleep "$MEMGUARD_INTERVAL"
    for h in "${NODES[@]}"; do
      if [ "$h" = "${NODES[0]}" ]; then
        av=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo 2>/dev/null)
      else
        av=$(ssh -n $SSH_OPTS "$SSH_USER@$h" "awk '/MemAvailable/{print int(\$2/1024)}' /proc/meminfo" 2>/dev/null)
      fi
      case "$av" in ''|*[!0-9]*) continue ;; esac
      if [ "$av" -lt "$MEMGUARD_MB" ]; then
        echo "[$(date +%T)] [memguard] $h MemAvailable=${av}MB < ${MEMGUARD_MB}MB — aborting tag=$TAG" | tee -a "$LOGDIR/${TAG}_memguard.log"
        for i in 0 1 2 3; do clean_tag "${NODES[$i]}"; done
        return 0
      fi
    done
  done
}

for i in 0 1 2 3; do clean_tag "${NODES[$i]}"; done

for r in 1 2 3; do
  h=${NODES[$r]}
  ( ssh $SSH_OPTS "$SSH_USER@$h" \
    "timeout --kill-after=30 $((MAXSECS+90)) docker run --name ${NAME_PREFIX}${r} $DOCKER_ARGS --entrypoint python3 $IMG /work/trainer/pipeline.py --config $CFG --rank $r --mode $MODE" > "$LOGDIR/${TAG}_rank${r}.log" 2>&1 ) &
  sleep 0.5
done
GUARD_PID=""
if [ "$MEMGUARD_MB" -gt 0 ] 2>/dev/null; then
  memguard &
  GUARD_PID=$!
fi
timeout --kill-after=30 "$MAXSECS" docker run --name ${NAME_PREFIX}0 $DOCKER_ARGS --entrypoint python3 $IMG /work/trainer/pipeline.py --config $CFG --rank 0 --mode $MODE > "$LOGDIR/${TAG}_rank0.log" 2>&1
RC=$?
[ -n "$GUARD_PID" ] && kill "$GUARD_PID" 2>/dev/null || true
sleep 4
for i in 0 1 2 3; do clean_tag "${NODES[$i]}"; done
wait
echo "[launch] mode=$MODE tag=$TAG rank0 rc=$RC" >> "$LOGDIR/${TAG}_launch.log"
exit $RC
