#!/bin/sh
# Cross-build the server for the Echo Dot (armv7 musl). Needs rustup's armv7-unknown-linux-musleabihf
# target and zig, which is the C compiler and linker. The binary lands in server/target/.
# `build.sh xn-test [cargo test args]` builds xn's tests for the Dot instead (the NEON kernels only
# exist there). Set CARGO_TARGET_ARMV7_UNKNOWN_LINUX_MUSLEABIHF_RUNNER=qemu-arm-static to run them.
here=$(cd "$(dirname "$0")" && pwd)
export PATH="$here/armbin:$PATH"
T=armv7_unknown_linux_musleabihf
export CC_$T=arm-linux-musleabihf-gcc CXX_$T=arm-linux-musleabihf-g++ AR_$T=arm-linux-musleabihf-ar
export CFLAGS_$T="-mcpu=cortex_a53 -mfpu=neon-fp-armv8"
export CARGO_TARGET_ARMV7_UNKNOWN_LINUX_MUSLEABIHF_LINKER=arm-linux-musleabihf-gcc
# RUSTC_BOOTSTRAP: 32-bit ARM's NEON intrinsics and its `neon` cfg are unstable.
export RUSTC_BOOTSTRAP=1
export RUSTFLAGS="-C target-cpu=cortex-a53 -C target-feature=+neon,+vfp4 -C link-self-contained=no -C codegen-units=1"
export CARGO_PROFILE_RELEASE_LTO=fat
if [ "$1" = xn-test ]; then
	shift
	unset CARGO_PROFILE_RELEASE_LTO
	cd "$here/../xn" &&
		exec nice cargo test --release --locked --target armv7-unknown-linux-musleabihf --lib "$@"
fi
cd "$here/../server" &&
	exec nice cargo build --release --target armv7-unknown-linux-musleabihf -p ptts-openai-server
