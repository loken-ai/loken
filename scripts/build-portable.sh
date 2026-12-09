#!/usr/bin/env bash
# One Linux x86-64 release archive that starts on the widest range of machines.
#
#   scripts/build-portable.sh           # build in a container, package into dist/
#   scripts/build-portable.sh --host    # build with this machine's toolchain instead
#
# Two archives come out. The light one holds the binaries and starts on any machine; the
# CUDA-libraries one holds lib/ with NVRTC, cuBLAS, cuBLASLt (and NCCL when this machine has it).
# Unpacked over the light archive it gives a GPU machine that needs only the NVIDIA driver. The
# binary opens lib/ beside itself before it looks anywhere else.
#
# What makes it portable:
#   - The CUDA libraries (driver, NVRTC, cuBLAS, NCCL), the OpenCL loader and the Vulkan loader
#     are opened at run time. A machine without them starts, reports no device, and serves on
#     the CPU.
#   - TLS is rustls with bundled roots: no OpenSSL, no system certificate store.
#   - The CUDA runtime and the C++ runtime are linked in.
#   - The CPU kernels are built for a fixed baseline (CPU_BASELINE), not for the build machine.
#   - The container build links against an old glibc, so the archive runs on that glibc and
#     every newer one. `--host` links against the host's, and the glibc check below reports it.
#
# Needs: git, tar, sha256sum, and either docker or (with --host) a Rust toolchain, a C/C++
# compiler and the CUDA toolkit. The CUDA toolkit is read from CUDA_PATH, else from nvcc.
#
# Settings (environment):
#   BASE_IMAGE       image the container build starts from (default ubuntu:22.04, or the ROCm
#                    development image of the host's ROCm version when FEATURES holds rocm)
#   CPU_BASELINE     value of -C target-cpu for the CPU kernels (default x86-64-v3: AVX2, FMA, BMI2)
#   MAX_GLIBC        highest glibc symbol version the binaries may need (default 2.34)
#   FEATURES         cargo features, comma separated (default: the crate's defaults plus vulkan,
#                    plus rocm when hipcc is found, so one binary serves NVIDIA and AMD cards)
#   ROCM_PATH        ROCm root, read from hipcc when unset
#   LOKEN_ROCM_ARCHS AMD targets to build for (default: every target build.rs lists)
#   CUDA_PATH        CUDA toolkit root
#   NCCL_LIB         path of libnccl.so.2 to bundle (default: the one ldconfig lists, if any)
#   CARGO_TARGET_DIR build directory (default: target in the repository)
#   DIST             output directory (default: dist)
#   BUILD_CACHE      cargo home shared between container builds (downloads, git sources)
#   CONTAINER_MEMORY memory limit of the build container, for example 24g
#   KEEP_IMAGE       set to keep the build image after the build
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

MODE=container
case "${1:-}" in
    "") ;;
    --host) MODE=host ;;
    *) echo "usage: $0 [--host]" >&2; exit 2 ;;
esac

CPU_BASELINE="${CPU_BASELINE:-x86-64-v3}"
MAX_GLIBC="${MAX_GLIBC:-2.34}"
crate_defaults="$(sed -n 's/^default = \[\(.*\)\]/\1/p' Cargo.toml | head -1 | tr -d ' "')"
if [ -z "${ROCM_PATH:-}" ] && command -v hipcc >/dev/null; then
    ROCM_PATH="$(dirname "$(dirname "$(readlink -f "$(command -v hipcc)")")")"
fi
if [ -z "${FEATURES:-}" ]; then
    FEATURES="$crate_defaults,vulkan"
    if [ -n "${ROCM_PATH:-}" ]; then
        FEATURES="$FEATURES,rocm"
    fi
fi
with_rocm=
case ",$FEATURES," in *,rocm,*) with_rocm=1 ;; esac
rocm_version=
if [ -n "$with_rocm" ]; then
    [ -x "${ROCM_PATH:-}/bin/hipcc" ] || { echo "FEATURES holds rocm but no hipcc under ROCM_PATH" >&2; exit 1; }
    rocm_version="$(cut -d- -f1 "$ROCM_PATH/.info/version" 2>/dev/null || true)"
    [ -n "$rocm_version" ] || { echo "no ROCm version under $ROCM_PATH/.info/version" >&2; exit 1; }
    BASE_IMAGE="${BASE_IMAGE:-rocm/dev-ubuntu-22.04:$rocm_version}"
fi
BASE_IMAGE="${BASE_IMAGE:-ubuntu:22.04}"
DIST="${DIST:-dist}"
ROOT="$PWD"
TARGET="${CARGO_TARGET_DIR:-$ROOT/target}"
BUILD_CACHE="${BUILD_CACHE:-${XDG_CACHE_HOME:-$HOME/.cache}/loken-portable}"
IMAGE="loken-portable-build"

if [ -z "${CUDA_PATH:-}" ]; then
    nvcc_bin="$(command -v nvcc || true)"
    [ -n "$nvcc_bin" ] || { echo "set CUDA_PATH or put nvcc on PATH" >&2; exit 1; }
    CUDA_PATH="$(dirname "$(dirname "$(readlink -f "$nvcc_bin")")")"
fi
[ -x "$CUDA_PATH/bin/nvcc" ] || { echo "no nvcc under CUDA_PATH=$CUDA_PATH" >&2; exit 1; }
[ -f "$CUDA_PATH/lib64/libcudart_static.a" ] \
    || { echo "no libcudart_static.a under $CUDA_PATH/lib64" >&2; exit 1; }

PROFILE_DIR="$TARGET/portable"
mkdir -p "$PROFILE_DIR" "$DIST"
PROFILE_DIR="$(cd "$PROFILE_DIR" && pwd)"

feature_args=()
[ -n "$FEATURES" ] && feature_args=(--features "$FEATURES")

cargo_build() {
    RUSTFLAGS="-C target-cpu=$CPU_BASELINE" \
    LOKEN_STATIC_CXX=1 \
    CARGO_TARGET_DIR="$PROFILE_DIR" \
    cargo build --release --locked --bins "${feature_args[@]}"
}

if [ "$MODE" = host ]; then
    export CUDA_PATH
    [ -n "$with_rocm" ] && export ROCM_PATH
    cargo_build
    RUSTC_VERSION="$(rustc --version)"
else
    command -v docker >/dev/null || { echo "docker not found (or use --host)" >&2; exit 1; }
    rust_version="$(rustc --version 2>/dev/null | cut -d' ' -f2 || true)"
    rust_version="${rust_version:-stable}"
    docker build -q -t "$IMAGE" - >/dev/null <<EOF
FROM $BASE_IMAGE
ENV DEBIAN_FRONTEND=noninteractive RUSTUP_HOME=/opt/rustup CARGO_HOME=/opt/cargo PATH=/opt/cargo/bin:\$PATH
RUN apt-get update \\
 && apt-get install -y --no-install-recommends build-essential pkg-config git curl ca-certificates cmake perl ${with_rocm:+rocwmma-dev} \\
 && rm -rf /var/lib/apt/lists/*
RUN curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain $rust_version
EOF
    mkdir -p "$BUILD_CACHE"
    git_common="$(cd "$(git rev-parse --git-common-dir)" && pwd)"
    docker run --rm ${CONTAINER_MEMORY:+--memory "$CONTAINER_MEMORY"} \
        -u "$(id -u):$(id -g)" -e HOME=/tmp \
        -e RUSTFLAGS="-C target-cpu=$CPU_BASELINE" -e LOKEN_STATIC_CXX=1 \
        -e CARGO_TARGET_DIR="$PROFILE_DIR" -e CUDA_PATH="$CUDA_PATH" \
        ${with_rocm:+-e ROCM_PATH=/opt/rocm} ${LOKEN_ROCM_ARCHS:+-e LOKEN_ROCM_ARCHS="$LOKEN_ROCM_ARCHS"} \
        -e PATH="$CUDA_PATH/bin:/opt/cargo/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin" \
        -v "$ROOT:$ROOT:ro" -v "$git_common:$git_common:ro" \
        -v "$PROFILE_DIR:$PROFILE_DIR" -v "$CUDA_PATH:$CUDA_PATH:ro" \
        -e CARGO_HOME=/cargo-cache -v "$BUILD_CACHE:/cargo-cache" \
        -w "$ROOT" "$IMAGE" \
        cargo build --release --locked --bins "${feature_args[@]}"
    RUSTC_VERSION="$(docker run --rm "$IMAGE" rustc --version)"
    [ -n "${KEEP_IMAGE:-}" ] || docker rmi "$IMAGE" >/dev/null
fi

BIN_DIR="$PROFILE_DIR/release"
[ -x "$BIN_DIR/lokend" ] && [ -x "$BIN_DIR/loken" ] || { echo "build produced no binaries" >&2; exit 1; }

# The check that makes the archive a promise: nothing the CUDA or OpenCL stacks provide is a
# load-time dependency, and no glibc symbol is newer than MAX_GLIBC.
allowed_needed='^(libc\.so\.6|libm\.so\.6|libgcc_s\.so\.1|libdl\.so\.2|libpthread\.so\.0|librt\.so\.1|libz\.so\.1|libzstd\.so\.1|ld-linux-x86-64\.so\.2|linux-vdso\.so\.1)$'
for bin in lokend loken; do
    needed="$(readelf -d "$BIN_DIR/$bin" | sed -n 's/.*Shared library: \[\(.*\)\]/\1/p; s/.*Bibliothèque partagée : \[\(.*\)\]/\1/p')"
    unexpected="$(printf '%s\n' "$needed" | grep -Ev "$allowed_needed" || true)"
    [ -z "$unexpected" ] || { echo "$bin needs libraries the target may lack: $unexpected" >&2; exit 1; }
    top="$(objdump -T "$BIN_DIR/$bin" | grep -o 'GLIBC_[0-9.]*' | sed 's/GLIBC_//' | sort -Vu | tail -1)"
    newest="$(printf '%s\n%s\n' "$top" "$MAX_GLIBC" | sort -V | tail -1)"
    [ "$newest" = "$MAX_GLIBC" ] \
        || { echo "$bin needs glibc $top, above MAX_GLIBC=$MAX_GLIBC" >&2; exit 1; }
    echo "$bin: needs glibc $top, libraries: $(echo $needed | tr '\n' ' ')"
done

VERSION="$("$BIN_DIR/lokend" --version | awk '{print $2}')"
COMMIT="$(git rev-parse --short=9 HEAD)"
NAME="loken-$VERSION-linux-x86_64"
STAGE="$(mktemp -d "$DIST/.stage-XXXXXX")"
trap 'rm -rf "$STAGE"' EXIT
mkdir -p "$STAGE/$NAME"
for bin in lokend loken; do
    strip -o "$STAGE/$NAME/$bin" "$BIN_DIR/$bin"
done
cp LICENSE-MIT LICENSE-APACHE NOTICE.md "$STAGE/$NAME/"

archs="$(grep -o 'code=sm_[0-9][0-9]*a\?' crates/loken-kernels/build.rs | sed 's/code=//' | sort -u | tr '\n' ' ')"
cuda_version="$(sed -n 's/.*"cuda" *: *{[^}]*"version" *: *"\([^"]*\)".*/\1/p' "$CUDA_PATH/version.json" 2>/dev/null | head -1)"
[ -n "$cuda_version" ] || cuda_version="$("$CUDA_PATH/bin/nvcc" --version | sed -n 's/.*release \([0-9.]*\).*/\1/p')"
features="${FEATURES:-$crate_defaults}"
rocm_line="none (built without rocm)"
if [ -n "$with_rocm" ]; then
    rocm_archs="${LOKEN_ROCM_ARCHS:-$(sed -n '/^const ROCM_ARCHS/,/^];/p' crates/loken-kernels/build.rs | grep -o '"gfx[0-9a-z]*"' | tr -d '"' | tr '\n' ' ')}"
    rocm_line="$rocm_version, targets $rocm_archs; the target needs the ROCm runtime (libamdhip64, hipRTC, hipBLAS) for AMD cards"
fi
cat > "$STAGE/$NAME/BUILD-INFO" <<EOF
version:        $VERSION
commit:         $COMMIT
rust:           $RUSTC_VERSION
cuda toolkit:   $cuda_version (kernels compiled with it; the target needs the CUDA 13 libraries for GPU use)
cuda archs:     $archs (SASS per architecture, plus compute_80 PTX for newer cards)
cuda tested:    sm_120 only; the other architectures are built for, untested on
rocm:           $rocm_line
cpu baseline:   $CPU_BASELINE
features:       $features
glibc needed:   $(objdump -T "$BIN_DIR/lokend" | grep -o 'GLIBC_[0-9.]*' | sed 's/GLIBC_//' | sort -Vu | tail -1)
build mode:     $MODE ($BASE_IMAGE)
runtime libs:   none required. CUDA driver, NVRTC, cuBLAS, NCCL, the ROCm runtime, the OpenCL loader and
                the Vulkan loader are opened when present; without them the server runs on the CPU. The archive
                named -cuda-libs carries NVRTC, cuBLAS and cuBLASLt in lib/.
EOF

tar --sort=name --owner=0 --group=0 --numeric-owner -C "$STAGE" -czf "$DIST/$NAME.tar.gz" "$NAME"
(cd "$DIST" && sha256sum "$NAME.tar.gz" > "$NAME.tar.gz.sha256" && cat "$NAME.tar.gz.sha256")
ls -l "$DIST/$NAME.tar.gz"

# The CUDA-libraries archive: each library under its SONAME, which is the name the binary asks for,
# and its unversioned name. The binaries look in lib/ beside themselves first (their RUNPATH).
LIBS_NAME="$NAME-cuda-libs"
LIBS_STAGE="$(mktemp -d "$DIST/.stage-XXXXXX")"
trap 'rm -rf "$STAGE" "$LIBS_STAGE"' EXIT
mkdir -p "$LIBS_STAGE/$NAME/lib"
soname_of() { LC_ALL=C readelf -d "$1" | sed -n 's/.*Library soname: \[\(.*\)\]/\1/p'; }
bundle() {
    local real soname
    real="$(readlink -f "$1")"
    soname="$(soname_of "$real")"
    [ -n "$soname" ] || { echo "no SONAME in $1" >&2; exit 1; }
    cp "$real" "$LIBS_STAGE/$NAME/lib/$soname"
    # The unversioned name too: a loader that asks for it first finds this copy, not another one
    # the machine has installed, which a process would then hold beside it.
    ln -sf "$soname" "$LIBS_STAGE/$NAME/lib/${soname%%.so*}.so"
    echo "$soname"
}
bundled=""
for lib in libnvrtc.so libnvrtc-builtins.so libcublas.so libcublasLt.so; do
    [ -e "$CUDA_PATH/lib64/$lib" ] || { echo "no $lib under $CUDA_PATH/lib64" >&2; exit 1; }
    bundled="$bundled $(bundle "$CUDA_PATH/lib64/$lib")"
done
nccl="${NCCL_LIB:-$( { /sbin/ldconfig -p 2>/dev/null || ldconfig -p 2>/dev/null || true; } | awk '/libnccl\.so\.2 /{print $NF; exit}')}"
if [ -n "$nccl" ] && [ -e "$nccl" ]; then
    bundled="$bundled $(bundle "$nccl")"
    [ ! -f /usr/share/doc/libnccl2/copyright ] || cp /usr/share/doc/libnccl2/copyright "$LIBS_STAGE/$NAME/LICENSE-NCCL.txt"
fi
cp "$CUDA_PATH/EULA.txt" "$LIBS_STAGE/$NAME/LICENSE-CUDA.txt"
cat > "$LIBS_STAGE/$NAME/lib/README" <<EOF
CUDA libraries redistributed under the NVIDIA CUDA Toolkit EULA (LICENSE-CUDA.txt) and, for
NCCL, its own licence (LICENSE-NCCL.txt). Unpack this archive over the loken archive of the same
version. Needs only the NVIDIA driver.
files:$bundled
EOF
tar --sort=name --owner=0 --group=0 --numeric-owner -C "$LIBS_STAGE" -czf "$DIST/$LIBS_NAME.tar.gz" "$NAME"
(cd "$DIST" && sha256sum "$LIBS_NAME.tar.gz" > "$LIBS_NAME.tar.gz.sha256" && cat "$LIBS_NAME.tar.gz.sha256")
ls -l "$DIST/$LIBS_NAME.tar.gz"
