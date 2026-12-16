#!/usr/bin/env bash
# Headless LiLi-OM demo: roscore + lili_om nodes (docker/demo.launch) + trajectory recorder,
# then `rosbag play` of a Livox Horizon bag. Prints `[demo] RESULT: PASS|FAIL`.
# Environment: DEMO_BAG [/data/FR_IOSB_Short.bag]  DEMO_CONFIG [config_fr_iosb.yaml]
#   DEMO_RATE [1.0]  DEMO_DURATION [0 = whole bag]  DEMO_OUT_DIR [new temporary directory]
#   DEMO_MAX_E2E [5.0] (PASS threshold in m on the end-to-end distance of the fused trajectory;
#   FR-IOSB sequences start and end at the same place, paper Tab. 2 reports 0.25 m for Short)
set -u
BAG="${DEMO_BAG:-/data/FR_IOSB_Short.bag}"
CONFIG="${DEMO_CONFIG:-config_fr_iosb.yaml}"
RATE="${DEMO_RATE:-1.0}"
DURATION="${DEMO_DURATION:-0}"
MAX_E2E="${DEMO_MAX_E2E:-5.0}"
OUT_DIR="${DEMO_OUT_DIR:-$(mktemp -d -t lili_om_demo.XXXXXX)}"
SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
mkdir -p "${OUT_DIR}"

# shellcheck disable=SC1091
source /catkin_ws/devel/setup.bash

if [[ ! -f "${BAG}" ]]; then
    echo "[demo] bag not found: ${BAG} (mount the data folder with -v <data>:/data:ro)"
    echo "[demo] RESULT: FAIL"
    exit 1
fi
echo "[demo] bag=${BAG} config=${CONFIG} rate=${RATE} duration=${DURATION} out=${OUT_DIR}"

PIDS=()
cleanup() {
    for pid in "${PIDS[@]}"; do kill -TERM "${pid}" 2>/dev/null; done
    sleep 3
    for pid in "${PIDS[@]}"; do kill -KILL "${pid}" 2>/dev/null; done
}
trap cleanup EXIT

roscore > "${OUT_DIR}/roscore.log" 2>&1 &
PIDS+=($!)
until rostopic list > /dev/null 2>&1; do sleep 0.5; done

roslaunch "${SCRIPT_DIR}/demo.launch" config:="${CONFIG}" > "${OUT_DIR}/lili_om.log" 2>&1 &
PIDS+=($!)
python3 "${SCRIPT_DIR}/record_trajectory.py" "${OUT_DIR}" > "${OUT_DIR}/recorder.log" 2>&1 &
REC_PID=$!
sleep 5

PLAY_ARGS=(-r "${RATE}" --clock -q)
if [[ "${DURATION}" != "0" ]]; then PLAY_ARGS+=(-u "${DURATION}"); fi
echo "[demo] playing bag ..."
START=$(date +%s)
rosbag play "${PLAY_ARGS[@]}" "${BAG}"
echo "[demo] bag finished after $(( $(date +%s) - START )) s wall time; letting the backend settle"
sleep 10

kill -TERM "${REC_PID}"
wait "${REC_PID}"
grep -E "Started|error|Error|died" "${OUT_DIR}/lili_om.log" | head -20
echo "[demo] ---- summary ----"
cat "${OUT_DIR}/summary.txt"
echo "[demo] outputs in ${OUT_DIR}"

E2E=$(sed -n 's/^odom_mapped: \([0-9]*\) poses.*end-to-end distance \([0-9.]*\) m$/\1 \2/p' "${OUT_DIR}/summary.txt")
if [[ -n "${E2E}" ]] && awk -v n="${E2E% *}" -v d="${E2E#* }" -v m="${MAX_E2E}" 'BEGIN { exit !(n > 100 && d < m) }'; then
    echo "[demo] RESULT: PASS (fused poses ${E2E% *}, end-to-end ${E2E#* } m < ${MAX_E2E} m)"
    exit 0
fi
echo "[demo] RESULT: FAIL (${E2E:-no fused trajectory})"
exit 1
