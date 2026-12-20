# DotTalker

Text-to-speech that runs on the Amazon Echo Dot 2 itself.

DotTalker is a port of the [Phonon](https://gradium.ai/blog/phonon-gets-smaller-dec-2026) 13M English model's server to the Echo Dot 2 (codename `biscuit`) running the open [TECHO5](https://github.com/HuskerMinion/techo5-dot) firmware. The Dot is a 512 MB armv7 board, so the server is built as a native binary and runs at low CPU priority beside the voice daemon.

## Status

Version 0.1.0, the initial release.

It runs on a Dot and speaks through it, from Home Assistant, at lowest CPU priority. Measured on
the Dot (MT8163, four Cortex-A53 at 1.3 GHz, `q8_0`, three threads), 20 December 2026:

- About 1.57x real time on a quiet Dot, for a reply of about 13 seconds. Long replies play without
  gaps.
- About 150 MB of memory.
- The server is restarted if it dies, and the default voice is primed at start.
- The wake word still interrupts a reply, with some lag.

## Layout

| Path | What it is |
| --- | --- |
| `server/` | [gradium-ai/xn-ptts](https://github.com/gradium-ai/xn-ptts) at `0fbffa0`, patched and cut down to the server and its libraries |
| `xn/` | [`xn`](https://github.com/LaurentMazare/xn) 0.2.16, patched with faster NEON kernels for 32-bit ARM |
| `build/` | Cross-build script and the zig compiler wrappers |
| `dot/` | Boot hook, run script and rollback for the Dot |

## Build and install

1. `rustup target add armv7-unknown-linux-musleabihf`, install zig, then run `build/build.sh`.
2. With SSH switched on for the Dot, copy the binary, `dot/run.sh` and the model folder to
   `/data/techo5-linux/phonon/` (as `ptts-openai-server`, `run.sh`, `model/`).
3. Write the Home Assistant host's address to `/data/techo5-linux/phonon/ha-address`.
4. Copy `dot/rc.local` to `/data/techo5-linux/rc.local`, make both scripts executable and reboot.
5. In Home Assistant add the Wyoming integration with the Dot's address and port 10200.

To remove it: `DOT=<dot address> HA=<home assistant address> dot/rollback.sh`.

## Model weights

This repository does not contain the Phonon weights. They are published by Gradium under CC BY-NC 4.0 and have to be obtained from their Hugging Face page. Check their terms before using them.

## Credits

- Phonon by Gradium.
- TECHO5 firmware by HuskerMinion.

## License

DotTalker's own scripts are MIT licensed (see `LICENSE`). `server/` is MIT OR Apache-2.0 (its licence files are
inside), and `xn/` is MIT/Apache-2.0 as its `Cargo.toml` says; `xn/third_party/` carries its own terms. The
Phonon model weights are covered by none of these; see Model weights above.
