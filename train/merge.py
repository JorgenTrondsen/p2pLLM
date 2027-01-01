"""merge.py DRAFTER MODEL.gguf OUT.gguf [--type Q8_0]: MODEL with the drafter train.py made, in the types of the one MODEL has
(--type: if it has none). Of a split model MODEL and OUT are the first part; the others are linked"""
import argparse
import ctypes
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party/llama.cpp/gguf-py"))
from gguf import GGMLQuantizationType, GGUFReader, GGUFValueType, GGUFWriter, quants  # noqa: E402

ggml = ctypes.CDLL(ROOT / "build/bin/libggml-base.so")
pointer, integer = ctypes.c_void_p, ctypes.c_int64
ggml.ggml_quantize_chunk.argtypes = [ctypes.c_int, pointer, pointer, integer, integer, integer, pointer]


def quantize(x, to):
    """an array of floats in one of ggml's types"""
    x = np.ascontiguousarray(x, np.float32)
    rows, width = x.size // x.shape[-1], x.shape[-1]
    out = np.empty(quants.quant_shape_to_byte_shape(x.shape, to), np.uint8)
    step = -(-rows // 64)

    def part(i):
        ggml.ggml_quantize_chunk(to, x.ctypes.data, out.ctypes.data, i * width, min(step, rows - i), width, None)

    with ThreadPoolExecutor(16) as pool:
        list(pool.map(part, range(0, rows, step)))
    return out


def rounded(x, to):
    """an array of floats as they are once stored in one of ggml's types"""
    data, out = quantize(x, to), np.empty(x.shape, np.float32)
    back = ggml["dequantize_row_q" + to.name[1:]]
    back.argtypes, back.restype = [pointer, pointer, integer], None
    back(data.ctypes.data, out.ctypes.data, x.size)
    return out


def convert(tensor, to):
    """a tensor's data in another type; vectors stay as they are"""
    if tensor.tensor_type == to or len(tensor.shape) < 2:
        return tensor.data, tensor.tensor_type
    return quantize(quants.dequantize(tensor.data, tensor.tensor_type), to), to


def main():
    a = argparse.ArgumentParser()
    a.add_argument("drafter")
    a.add_argument("model", type=Path)
    a.add_argument("out", type=Path)
    a.add_argument("--type", default="Q8_0")
    a = a.parse_args()
    with tempfile.TemporaryDirectory(dir=a.out.parent) as tmp:
        file = Path(tmp, "drafter.gguf")
        converter = ROOT / "third_party/llama.cpp/convert_hf_to_gguf.py"
        subprocess.run([sys.executable, converter, a.drafter, "--mtp", "--outtype", "bf16", "--outfile", file], check=True)
        model, drafter = GGUFReader(a.model), GGUFReader(file)
        arch = model.fields["general.architecture"].contents()
        value = lambda f, key: f.fields[f"{arch}.{key}"].contents() if f"{arch}.{key}" in f.fields else 0
        layers = value(drafter, "block_count") - value(drafter, "nextn_predict_layers")
        ours = lambda name: name.startswith("blk.") and int(name.split(".")[1]) >= layers

        old = {t.name: t.tensor_type for t in model.tensors if ours(t.name)}
        usual = old.get(f"blk.{layers}.nextn.eh_proj.weight", GGMLQuantizationType[a.type])
        tensors = [(t.name, t.data, t.tensor_type) for t in model.tensors if t.name not in old]
        for t in drafter.tensors:
            if ours(t.name):        # the experts' router stays exact, as in llama.cpp's own files
                to = old.get(t.name, t.tensor_type if "ffn_gate_inp" in t.name else usual)
                tensors.append((t.name, *convert(t, to)))

        out = GGUFWriter(a.out, arch)
        for key, field in model.fields.items():
            if key.startswith("GGUF.") or key == "general.architecture":
                continue
            content = field.contents()
            if key.startswith(arch + ".") and key in drafter.fields:    # how many layers there are, with the drafter's
                content = drafter.fields[key].contents()
            if key == "split.tensors.count":
                content += len(tensors) - len(model.tensors)
            kind = field.types[0]
            out.add_key_value(key, content, kind, field.types[-1] if kind == GGUFValueType.ARRAY else None)
        if f"{arch}.nextn_predict_layers" not in model.fields:
            out.add_uint32(f"{arch}.nextn_predict_layers", value(drafter, "nextn_predict_layers"))
        for name, data, kind in tensors:
            out.add_tensor_info(name, data.shape, data.dtype, data.nbytes, kind)
        out.write_header_to_file()
        out.write_kv_data_to_file()
        out.write_ti_data_to_file()
        for _, data, _ in tensors:
            out.write_tensor_data(data)
        out.close()
    model, _, parts = a.model.name.partition("-00001-of-")
    for part in a.model.parent.glob(f"{model}-*-of-{parts}") if parts else []:
        link = a.out.with_name(a.out.name.partition("-00001-of-")[0] + part.name.removeprefix(model))
        if not link.exists():
            link.symlink_to(part.resolve())


if __name__ == "__main__":
    main()
