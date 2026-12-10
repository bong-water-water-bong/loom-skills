# Strix Halo (gfx1151)

Ryzen AI Max+ 395, 40 CUs, LPDDR5X-8000 on a 256-bit bus: 256 GB/s peak, 228 GB/s measured streaming read (Loom 1 GiB read kernel on a DevLab runner, with and without the active wait, run 44388427539); 59 TFLOP/s dense f16 spec, never sustained: random-data WMMA holds 43.8 TFLOP/s at the 85 W BIOS balanced limit (DevLab runners; the roofline default) and 48.4 at 123 W (BIOS performance), see prefill.md.
GPU memory is system RAM (`memory_bytes: null` here: there is no device pool to clamp to). DevLab runners:
`[strix-halo, devlab-dispatch, Linux, self-hosted]` - always include `Linux`, or a job can land on a Windows runner. The card's
default preset (`<first>`) is tuned here; no fit table (every package fits).
Serving: `--pool_backing=fixed` (`card.serve_args`, no `--memory_bytes`), as on the R9700: hrx-loom 0.2.0's elastic backing costs Strix 5-8 % steady prefill
and a 3-request ramp; fixed backing commits the preset's `context_capacity` KV and the weights eagerly. `--memory_bytes` stays the elastic option (several models share one budget).
Stock hosts: on hrx-loom 0.3 omit `--parameter_mode=preload` (0.3 rejects it and its default file-backed loader is the serving path). The 0.2 workaround was preload up to 40 GB of weights (`card.preload_max_weight_bytes`, decimal) for ROCm/hrx-system#3332: the 0.2 default mode failed under the stock 8 MiB memlock on Linux 7.0; the preloaded host copy shared the 128 GB with GPU memory (35B-A3B passed, the 122B OOMs), and a larger 0.2 package kept the default mode with a `systemd-run --user ... -p SystemCallFilter=~io_uring_setup` Quick start (or a raised `ulimit -l`). That is history: `card_lib.card_serve_args` / `package_serve_args` emit only the GPU's flags now.

Data: `device.json` (card entry, roofline preset, runner, DevLab device block).
