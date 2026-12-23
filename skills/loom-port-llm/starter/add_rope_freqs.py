#!/usr/bin/env python3
"""Copy a llama-arch GGUF and add its authors' rope_freqs.weight (llama.cpp divides pair j's RoPE frequency by it).

usage: python add_rope_freqs.py MODEL.gguf OFFICIAL_CONFIG.json OUT.gguf   (needs gguf + numpy)

When the GGUF has no rope_freqs.weight tensor but the official config.json declares rope_scaling longrope (or the
factors were taken from it by inspect_gguf.py --config), llama.cpp on the ORIGINAL GGUF runs plain RoPE -- not the
authors' model. The tests' llama.cpp reference must be recorded on this patched GGUF (and the package's
llm_config.json carries the same table as rope_freq_factors). Only a llama-arch GGUF is patched.
"""
import json
import sys

import numpy as np
from gguf import GGUFReader, GGUFValueType, GGUFWriter


def main(argv):
    if len(argv) != 3:
        sys.exit(__doc__.strip().splitlines()[2])
    src, cfg, dst = argv
    rs = json.load(open(cfg, encoding="utf-8")).get("rope_scaling") or {}
    lf = rs.get("long_factor") or rs.get("short_factor")
    if not isinstance(lf, list):
        sys.exit("STOP: the official config has no rope_scaling long_factor/short_factor list")
    lf = np.array(lf, dtype=np.float32)
    r = GGUFReader(src)
    arch = bytes(r.fields["general.architecture"].parts[-1]).decode()
    if arch != "llama":
        sys.exit(f"STOP: arch {arch!r}: this helper patches llama-arch GGUFs only")
    w = GGUFWriter(dst, arch)
    for k, f in r.fields.items():
        if k.startswith("GGUF.") or k == "general.architecture":
            continue
        t = f.types[0]
        if t == GGUFValueType.ARRAY:
            st = f.types[1]
            if st == GGUFValueType.STRING:
                v = [bytes(f.parts[i]).decode("utf-8", "replace") for i in f.data]
            else:
                v = [f.parts[i].tolist()[0] for i in f.data]
            w.add_key_value(k, v, t, sub_type=st)
        elif t == GGUFValueType.STRING:
            w.add_key_value(k, bytes(f.parts[f.data[0]]).decode("utf-8", "replace"), t)
        else:
            w.add_key_value(k, f.parts[f.data[0]].tolist()[0], t)
    for t in r.tensors:
        w.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
    w.add_tensor_info("rope_freqs.weight", lf.shape, lf.dtype, lf.nbytes)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()
    for t in r.tensors:
        w.write_tensor_data(t.data)
    w.write_tensor_data(lf)
    w.close()
    print("wrote", dst, "rope_freqs", lf[:3], lf[-3:])


if __name__ == "__main__":
    main(sys.argv[1:])
