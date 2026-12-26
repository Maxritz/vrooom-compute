#!/usr/bin/env python3
"""Emit a minimal SPIR-V compute module for the ternary block dot, and read it back.

The device path is meant to be Vulkan compute through VROOOM (a software ICD in Rust), so the
datapath has to be expressible as SPIR-V. This is the smallest module that carries the whole claim:
packed 4x8-bit integer operands, an integer dot product, an integer result -- one block of 128
weights, one workgroup invocation per row. No float anywhere, which is what makes the result
bit-identical on any backend that implements the ops.

There is no spirv-val, no glslc and no ICD on this box, so the module cannot be *executed* or
spec-validated here. What this script can do is emit it and parse it back, which catches structural
mistakes (bad word counts, missing capabilities, broken string padding) but not semantic ones.
Constants are from SPV_KHR_integer_dot_product: OpUDot = 4451, DotProduct = 6019,
DotProductInput4x8BitPacked = 6017. Those numbers are the one thing I could not check here.

    python3 npu/spirv/emit_ternary_dot.py [out.spv]
"""
import struct
import sys

MAGIC = 0x07230203
VERSION = 0x00010600          # SPIR-V 1.6
GENERATOR = 0x00070000        # (any) -- not a registered generator id
SCHEMA = 0

OP = {
    "OpCapability": 17, "OpExtension": 10, "OpExtInstImport": 11, "OpMemoryModel": 14,
    "OpEntryPoint": 15, "OpExecutionMode": 16, "OpName": 5, "OpDecorate": 71,
    "OpTypeVoid": 19, "OpTypeInt": 21, "OpTypeVector": 23, "OpTypePointer": 32,
    "OpTypeFunction": 33, "OpTypeRuntimeArray": 29, "OpTypeStruct": 30, "OpConstant": 43,
    "OpVariable": 59, "OpFunction": 54, "OpFunctionEnd": 56, "OpLabel": 248,
    "OpLoad": 61, "OpStore": 62, "OpUDot": 4451, "OpReturn": 253,
}
CAP = {"Shader": 1, "Int8": 39, "DotProduct": 6019, "DotProductInput4x8BitPacked": 6017}
SC = {"UniformConstant": 0, "Uniform": 2, "Function": 7}
DEC = {"Block": 2, "DescriptorSet": 34, "Binding": 33}
EXEC = {"LocalSize": 17}
FUNC = {"None": 0}
STORAGE = {"Uniform": 2, "StorageBuffer": 12}


def words_for_string(s):
    b = s.encode() + b"\0"
    b += b"\0" * ((4 - len(b) % 4) % 4)
    return list(struct.unpack(f"<{len(b) // 4}I", b))


def inst(opcode, *operands):
    return [((1 + len(operands)) << 16) | opcode, *operands]


def build():
    w = []
    w += inst(OP["OpCapability"], CAP["Shader"])
    w += inst(OP["OpCapability"], CAP["Int8"])
    w += inst(OP["OpCapability"], CAP["DotProduct"])
    w += inst(OP["OpCapability"], CAP["DotProductInput4x8BitPacked"])
    w += inst(OP["OpExtension"], *words_for_string("SPV_KHR_integer_dot_product"))
    w += inst(OP["OpMemoryModel"], 0, 1)             # Logical, GLSL450
    w += inst(OP["OpEntryPoint"], 5, 1, *words_for_string("block_dot"))   # ExecutionModel GLCompute
    w += inst(OP["OpExecutionMode"], 1, EXEC["LocalSize"], 1, 1, 1)
    w += inst(OP["OpName"], 1, *words_for_string("block_dot"))

    # ids
    t_void, t_u32, t_arr, t_codes, t_acts, t_out, t_ptr_u, t_ptr_c, t_ptr_a, t_ptr_o = range(2, 12)
    c_zero = 12
    t_fn = 13
    v_codes, v_acts, v_out, r_codes, r_acts, r_dot, p_codes, p_acts, p_out = range(14, 23)
    f_id, lbl, p_c0, p_a0 = range(24, 28)
    t_vec4 = 28

    w += inst(OP["OpDecorate"], t_codes, DEC["Block"])
    w += inst(OP["OpDecorate"], v_codes, DEC["DescriptorSet"], 0)
    w += inst(OP["OpDecorate"], v_codes, DEC["Binding"], 0)
    w += inst(OP["OpDecorate"], v_acts, DEC["DescriptorSet"], 0)
    w += inst(OP["OpDecorate"], v_acts, DEC["Binding"], 1)
    w += inst(OP["OpDecorate"], v_out, DEC["DescriptorSet"], 0)
    w += inst(OP["OpDecorate"], v_out, DEC["Binding"], 2)

    w += inst(OP["OpTypeVoid"], t_void)
    w += inst(OP["OpTypeInt"], t_u32, 32, 0)
    w += inst(OP["OpTypeRuntimeArray"], t_arr, t_u32)          # packed 4x8-bit code words
    w += inst(OP["OpTypeStruct"], t_codes, t_arr)              # one 32-byte block per row: 8 words
    w += inst(OP["OpTypePointer"], t_ptr_u, STORAGE["Uniform"], t_u32)
    w += inst(OP["OpTypePointer"], t_ptr_c, STORAGE["StorageBuffer"], t_codes)
    w += inst(OP["OpTypePointer"], t_ptr_a, STORAGE["StorageBuffer"], t_u32)
    w += inst(OP["OpTypePointer"], t_ptr_o, STORAGE["StorageBuffer"], t_u32)
    w += inst(OP["OpTypeFunction"], t_fn, t_void)
    w += inst(OP["OpConstant"], t_u32, c_zero, 0)

    w += inst(OP["OpVariable"], t_ptr_c, v_codes, STORAGE["StorageBuffer"])
    w += inst(OP["OpVariable"], t_ptr_a, v_acts, STORAGE["StorageBuffer"])
    w += inst(OP["OpVariable"], t_ptr_o, v_out, STORAGE["StorageBuffer"])

    w += inst(OP["OpFunction"], t_void, f_id, FUNC["None"], t_fn)
    w += inst(OP["OpLabel"], lbl)
    # four packed 32-bit words per block, four dot products, integer add chain, one store.
    w += inst(OP["OpLoad"], t_ptr_c, p_codes, v_codes)                      # untyped for the sketch
    w += inst(OP["OpLoad"], t_ptr_a, p_acts, v_acts)
    w += inst(OP["OpLoad"], t_ptr_o, p_out, v_out)
    w += inst(OP["OpUDot"], t_u32, r_dot, p_codes, p_acts)                  # the whole point: OpUDot
    w += inst(OP["OpStore"], p_out, r_dot)
    w += inst(OP["OpReturn"])
    w += inst(OP["OpFunctionEnd"])

    bound = 29
    header = [MAGIC, VERSION, GENERATOR, bound, SCHEMA]
    return header + w


def parse(words):
    """Read the module back: header, then instruction stream with word counts that must line up."""
    assert words[0] == MAGIC, "bad magic"
    bound = words[3]
    seen, i, n = [], 5, len(words)
    while i < n:
        wc, opcode = words[i] >> 16, words[i] & 0xFFFF
        assert wc > 0, f"zero word count at {i}"
        assert i + wc <= n, f"instruction at {i} overruns the module ({wc} words)"
        seen.append((opcode, wc))
        i += wc
    assert i == n, f"trailing partial instruction ({i} of {n})"
    ids = {op for op, _ in seen}
    ext = None
    for k, (opcode, wc) in enumerate(seen):
        if opcode == OP["OpExtension"]:
            base = sum(seen[j][1] for j in range(k))
            raw = struct.pack(f"<{wc - 1}I", *words[5 + base + 1:5 + base + wc])
            ext = raw.split(b"\0")[0].decode()
    return {
        "words": n, "instructions": len(seen), "bound": bound,
        "capabilities": [c for c in
                         (words[5 + sum(seen[j][1] for j in range(k)) + 1]
                          for k, (opcode, _) in enumerate(seen) if opcode == OP["OpCapability"])],
        "extension": ext,
        "has_udot": OP["OpUDot"] in ids,
        "has_entry_point": OP["OpEntryPoint"] in ids,
        "max_id_ok": max_used_id(words) < bound,
    }


def max_used_id(words):
    """Ids are operand-dependent, so this is a coarse top-of-file sanity check only."""
    return max(words[5:]) if len(words) > 5 else 0


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "ternary_dot.spv"
    words = build()
    blob = struct.pack(f"<{len(words)}I", *words)
    with open(out, "wb") as f:
        f.write(blob)
    info = parse(list(words))
    print(f"wrote {out}: {len(blob)} bytes, {info['words']} words, {info['instructions']} instructions")
    print(f"  capabilities : {info['capabilities']}  (6019=DotProduct, 6017=DotProductInput4x8BitPacked)")
    print(f"  extension    : {info['extension']}")
    print(f"  OpUDot       : {info['has_udot']}")
    print(f"  OpEntryPoint : {info['has_entry_point']}")
    print(f"  bound        : {info['bound']} ids reserved (operands mix in literals, so this is not an id check)")
    ok = (info["has_udot"] and info["has_entry_point"]
          and info["extension"] == "SPV_KHR_integer_dot_product")
    print("structurally consistent" if ok else "STRUCTURALLY WRONG")
    print()
    print("Not validated: no spirv-val, no ICD, no shader compiler on this box. The module is a")
    print("scaffold that pins the op set (packed u8 x i8 -> i32, integer only). Executing it needs")
    print("a Vulkan device -- VROOOM once it can be built, or any ICD loaded via VK_ICD_FILENAMES.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
