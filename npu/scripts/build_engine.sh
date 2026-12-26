#!/usr/bin/env bash
# Build openset-llm (the engine) locally, so the device has a real CPU reference to be measured
# against. The engine is PrismML's llama.cpp fork at a pinned SHA plus `patches/*` and `kernels/*`
# from https://github.com/opensetlabs/openset-llm -- the kernels are the whole point, a plain fork
# build is 2.4x slower on the same weights and is not the reference anyone should quote.
#
#   npu/scripts/build_engine.sh [--engine-src DIR] [--fork DIR] [--build DIR] [--jobs N] [--portable]
#
# Why not just run the engine's own install.sh: it downloads the model from Hugging Face (unreachable
# from this sandbox) and refuses to build below the model's RAM floor. The engine itself has no such
# requirements, so this script does only the part that matters here: fetch -> patch -> build -> check.
#
# Everything is skipped if it is already in place, so re-running is cheap.
set -euo pipefail

FORK_URL=https://github.com/PrismML-Eng/llama.cpp
FORK_SHA=e3de715222b2667c54a267441159a5729f11155e
SRC=""
FORK=""
BUILD=""
JOBS=""
PORTABLE=0

while [ $# -gt 0 ]; do
  case $1 in
    --engine-src) SRC=$2; shift ;;
    --fork)       FORK=$2; shift ;;
    --build)      BUILD=$2; shift ;;
    --jobs)       JOBS=$2; shift ;;
    --portable)   PORTABLE=1 ;;
    -h|--help)    sed -n '2,14p' "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
  shift
done

say() { printf '\033[1m==> %s\033[0m\n' "$*"; }
die() { printf '\033[31merror:\033[0m %s\n' "$*" >&2; exit 1; }

SRC=${SRC:-/tmp/openset-llm}
FORK=${FORK:-/tmp/llama-fork}
BUILD=${BUILD:-$FORK/build-engine}
[ -d "$SRC/kernels" ] || die "no engine source at $SRC (git clone --depth 1 https://github.com/opensetlabs/openset-llm $SRC)"
[ -f "$SRC/patches/apply.sh" ] || die "$SRC has no patches/apply.sh"

if [ ! -d "$FORK/.git" ]; then
  say "Cloning $FORK_URL @ ${FORK_SHA:0:7}"
  git clone "$FORK_URL" "$FORK" || die "clone failed"
fi
[ "$(git -C "$FORK" rev-parse --short=7 HEAD)" = "${FORK_SHA:0:7}" ] || {
  say "Checking out the pinned fork commit ${FORK_SHA:0:7}"
  git -C "$FORK" fetch --depth 1 origin "$FORK_SHA" || die "could not fetch $FORK_SHA"
  git -C "$FORK" checkout -q "$FORK_SHA"
}

say "Applying the engine's patches and kernels"
sh "$SRC/patches/apply.sh" "$FORK"

if [ -z "$JOBS" ]; then
  JOBS=$(nproc)
  # one compiler per ~1 GiB of available memory: this box has 4 GiB and 2 vCPUs, and 4 jobs OOM it
  avail_gib=$(( $(awk '/^MemAvailable:/ {print $2}' /proc/meminfo) / 1048576 ))
  [ "$avail_gib" -lt "$JOBS" ] && JOBS=$avail_gib
  [ "$JOBS" -lt 1 ] && JOBS=1
fi

common=(-DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF)
if [ "$PORTABLE" = 1 ]; then
  flags=(-DGGML_NATIVE=OFF -DBUILD_SHARED_LIBS=ON -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON
         -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON "-DCMAKE_INSTALL_RPATH=\$ORIGIN")
else
  flags=(-DGGML_NATIVE=ON -DBUILD_SHARED_LIBS=OFF)
fi
say "Configuring ($([ "$PORTABLE" = 1 ] && echo portable || echo native))"
cmake -S "$FORK" -B "$BUILD" "${common[@]}" "${flags[@]}" > "$BUILD.configure.log" 2>&1 \
  || { tail -20 "$BUILD.configure.log"; die "configure failed"; }

# llama-bench and llama-cli are what the device comparison needs. llama-server pulls in the web UI
# (a full vite build) and is only worth it for serving; ask for it with --server.
targets=(llama-bench llama-cli)
[ "${WITH_SERVER:-0}" = 1 ] && targets+=(llama-server)
say "Building: ${targets[*]} (-j $JOBS)"
cmake --build "$BUILD" -j "$JOBS" --target "${targets[@]}" > "$BUILD.build.log" 2>&1 \
  || { tail -30 "$BUILD.build.log"; die "build failed (log: $BUILD.build.log)"; }

BIN=$BUILD/bin
for b in "${targets[@]}"; do [ -x "$BIN/$b" ] || die "$b was not produced"; done

say "Built"
"$BIN/llama-bench" --version 2>/dev/null | head -2 || true
echo "  engine id: $FORK_SHA $(cat "$SRC/patches/apply.sh" "$SRC"/patches/*.patch "$SRC"/kernels/* | cksum | cut -d' ' -f1)"
echo "  binaries : $BIN"
echo
echo "Compare the device against this engine (never against the plain fork alone):"
echo "  python3 npu/scripts/bench_compare.py --models MODEL.gguf \\"
echo "    --device-bench BUILD_DIR/npu_prefill_bench \\"
echo "    --llama-bench \"openset-llm=$BIN/llama-bench,llama.cpp=OTHER/llama-bench\" \\"
echo "    --threads 2 --reps 3"
