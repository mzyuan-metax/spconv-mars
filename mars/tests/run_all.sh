#!/usr/bin/env bash
# spconv-mars functional test runner — one-click reproducible entry.
#
# Tracks:
#   1. cpu_*       : CPU reference path vs independent dense fp64 refs,
#                    and (when the vendor venv exists) vs the vendor oracle
#   2. gpu_oracle  : GPU cases, vendor oracle npz vs port npz (optional)
#   3. gpu_dense   : GPU cases vs independent dense torch references
#   4. api_surface : function-by-function API surface validation
#
# All tracks import spconv (which initializes CUDA), so the whole run holds
# the shared GPU lock (flock) and pins CUDA_VISIBLE_DEVICES=1.
#
# Environment (defaults target the offline real-card machine):
#   PORT_VENV   port venv python           (default /home/test/venv-spconv/bin/python)
#   VENDOR_VENV vendor oracle venv python  (default /home/test/venv-spconv-vendor/bin/python;
#                                            vendor steps are skipped when absent)
#   GPU_LOCK    lock file                  (default /home/test/.gpu-test.lock)
#   GPU_LOCK_TIMEOUT  flock wait seconds   (default 7200)
#   SKIP_GPU_LOCK=1  skip flock (local dry runs only)
#   USE_INSTALLED=1  test the installed wheel instead of the repo tree
#   OUT_DIR     artifact directory         (default <repo>/mars/tests/out)
#
# Exit code: 0 = all hard-gate tracks PASS; 4 = repo structure self-check
# failure; 1 = test failure.

set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# mars/tests -> mars -> repo root (two levels up; self-checked below)
REPO="$(cd "$HERE/../.." && pwd)"

# --- repo structure self-check (runner reproducibility gate) ---
if [ ! -f "$REPO/spconv/backend.py" ]; then
    echo "FATAL: repo structure self-check failed: $REPO/spconv/backend.py not found" >&2
    echo "       (run_all.sh must live in <repo>/mars/tests/)" >&2
    exit 4
fi

PORT_VENV="${PORT_VENV:-/home/test/venv-spconv/bin/python}"
VENDOR_VENV="${VENDOR_VENV:-/home/test/venv-spconv-vendor/bin/python}"
GPU_LOCK="${GPU_LOCK:-/home/test/.gpu-test.lock}"
GPU_LOCK_TIMEOUT="${GPU_LOCK_TIMEOUT:-7200}"
OUT_DIR="${OUT_DIR:-$HERE/out}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
export OUT_DIR
mkdir -p "$OUT_DIR"

# port tests exercise the repo tree unless USE_INSTALLED=1
if [ "${USE_INSTALLED:-0}" = "1" ]; then
    PP=""
else
    PP="PYTHONPATH=$REPO"
fi

run_step() {  # run_step <name> <logfile> <cmd...>
    local name="$1" log="$2"; shift 2
    echo "=== STEP $name ==="
    if "$@" > "$OUT_DIR/$log" 2>&1; then
        echo "--- $name: PASS (log: out/$log)"
        return 0
    else
        local rc=$?
        echo "--- $name: FAIL rc=$rc (log: out/$log)"
        tail -5 "$OUT_DIR/$log"
        return $rc
    fi
}

main() {
    declare -a FAILED=()

    # --- 1. CPU reference track ---
    run_step cpu_port_cases cpu_port_cases.log \
        env OUT_TAG=port OUT_DIR="$OUT_DIR" $PP "$PORT_VENV" \
        "$HERE/cpu_cases.py" || FAILED+=("cpu_port_cases")

    if [ -x "$VENDOR_VENV" ]; then
        # the vendor native CPU path crashes on the transposed case;
        # isolate it (dense reference covers transposed on the port side)
        run_step cpu_vendor_cases cpu_vendor_cases.log \
            env OUT_TAG=vendor SKIP_CASES=tw OUT_DIR="$OUT_DIR" \
            "$VENDOR_VENV" "$HERE/cpu_cases.py" \
            || FAILED+=("cpu_vendor_cases")
        run_step cpu_verify cpu_verify.log \
            env $PP "$PORT_VENV" "$HERE/cpu_verify.py" \
            --inputs "$OUT_DIR/cpu_port.npz" --vendor "$OUT_DIR/cpu_vendor.npz" \
            || FAILED+=("cpu_verify")
    else
        echo "=== STEP cpu_vendor: SKIPPED (vendor venv absent) ==="
        run_step cpu_verify cpu_verify.log \
            env $PP "$PORT_VENV" "$HERE/cpu_verify.py" \
            --inputs "$OUT_DIR/cpu_port.npz" \
            || FAILED+=("cpu_verify")
    fi

    # --- 2. GPU oracle track (vendor npz vs port npz) ---
    if [ -x "$VENDOR_VENV" ]; then
        run_step gpu_vendor_cases gpu_vendor_cases.log \
            env OUT_TAG=vendor OUT_DIR="$OUT_DIR" "$VENDOR_VENV" "$HERE/gpu_cases.py" \
            || FAILED+=("gpu_vendor_cases")
        run_step gpu_port_cases gpu_port_cases.log \
            env OUT_TAG=port NO_TF32=1 OUT_DIR="$OUT_DIR" $PP \
            "$PORT_VENV" "$HERE/gpu_cases.py" \
            || FAILED+=("gpu_port_cases")
        run_step gpu_oracle_compare gpu_oracle_compare.log \
            "$PORT_VENV" "$HERE/compare_runs.py" \
            "$OUT_DIR/gpu_vendor.npz" "$OUT_DIR/gpu_port.npz" \
            || FAILED+=("gpu_oracle_compare")
    else
        echo "=== STEP gpu_oracle: SKIPPED (vendor venv absent) ==="
    fi

    # --- 3. GPU dense reference track (port venv, strict fp32) ---
    run_step gpu_dense_ref gpu_dense_ref.log \
        env NO_TF32=1 $PP "$PORT_VENV" "$HERE/test_dense_ref.py" \
        || FAILED+=("gpu_dense_ref")

    # --- 4. API surface track ---
    run_step api_surface api_surface.log \
        env OUT_DIR="$OUT_DIR" $PP "$PORT_VENV" "$HERE/test_api_surface.py" \
        || FAILED+=("api_surface")

    echo
    if [ "${#FAILED[@]}" -eq 0 ]; then
        echo "RUN_ALL SUMMARY: PASS (all tracks)"
        return 0
    else
        echo "RUN_ALL SUMMARY: FAIL — ${FAILED[*]}"
        return 1
    fi
}

if [ "${SKIP_GPU_LOCK:-0}" = "1" ]; then
    main
    exit $?
fi
exec flock -w "$GPU_LOCK_TIMEOUT" "$GPU_LOCK" -c \
    "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES OUT_DIR=$OUT_DIR \
     PORT_VENV=$PORT_VENV VENDOR_VENV=$VENDOR_VENV USE_INSTALLED=${USE_INSTALLED:-0} \
     SKIP_GPU_LOCK=1 bash '$HERE/run_all.sh'"