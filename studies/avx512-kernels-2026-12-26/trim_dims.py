#!/usr/bin/env python3
"""Rewrites the header of a GGUF v3 file so that shapes lose their trailing ones: trim_dims.py IN OUT.

llama.cpp at 06a0bf6 writes four dimensions for every tensor (ggml/src/gguf.cpp), and MiniInfer expects the matrices of a model to have two.
Metadata, tensor order, offsets and data are copied as they are.
"""
import shutil
import struct
import sys

SIZE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
ALIGN = 32  # the default; a file that sets general.alignment is refused


def pad(n):
    return -n % ALIGN


with open(sys.argv[1], "rb") as f, open(sys.argv[2], "wb") as out:
    def num(fmt):
        return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]

    def skip(kind):
        if kind == 8:
            f.seek(num("Q"), 1)
        elif kind == 9:
            of, n = num("I"), num("Q")
            if of in SIZE:
                f.seek(SIZE[of] * n, 1)
            else:
                for _ in range(n):
                    skip(of)
        else:
            f.seek(SIZE[kind], 1)

    assert f.read(4) == b"GGUF" and num("I") == 3
    tensors, entries = num("Q"), num("Q")
    for _ in range(entries):
        assert f.read(num("Q")) != b"general.alignment"
        skip(num("I"))
    infos = f.tell()
    f.seek(0)
    out.write(f.read(infos))
    for _ in range(tensors):
        name = f.read(num("Q"))
        dims = [num("Q") for _ in range(num("I"))]
        while len(dims) > 1 and dims[-1] == 1:
            dims.pop()
        out.write(struct.pack("<Q", len(name)) + name + struct.pack(f"<I{len(dims)}Q", len(dims), *dims) + f.read(12))
    f.seek(pad(f.tell()), 1)
    out.write(bytes(pad(out.tell())))
    shutil.copyfileobj(f, out, 1 << 24)
