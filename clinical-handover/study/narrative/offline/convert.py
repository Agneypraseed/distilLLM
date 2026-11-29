"""Internal wrapper for the pinned converter and its large token embedding."""

from functools import partial
from pathlib import Path
import sys

from export import DTYPE_BYTES, decode, read_exact, tensor_header
from tokenizer_check import pre_tokenizer
import json


def main():
    source, expected_pre, model, *options = sys.argv[1:]
    model = Path(model)
    archive = json.loads((model / "tokenizer.json").read_bytes())
    if pre_tokenizer(archive) != expected_pre:
        raise ValueError("Converter pre-tokenizer override does not match the archived tokenizer")
    source = Path(source)
    sys.path[:0] = [str(source), str(source / "gguf-py")]

    import gguf
    import numpy as np
    from conversion.base import TextModel
    from conversion.qwen import Qwen3_5TextModel, Qwen3Model
    from convert_hf_to_gguf import main as native_converter

    def load_rows(shard, absolute_start, rows, width, dtype):
        with shard.open("rb") as stream:
            stream.seek(absolute_start)
            buf = read_exact(stream, rows * width * DTYPE_BYTES[dtype])
        values = decode(buf, dtype).reshape(rows, width)
        if not np.isfinite(values).all():
            raise ValueError("Non-finite token embedding weights")
        return values

    def bounded_embedding(converter_class, stored_name):
        original = converter_class.modify_tensors

        def modify(self, tensor, name, block_id):
            for target, value in original(self, tensor, name, block_id):
                if target != "token_embd.weight":
                    yield target, value
                    continue
                index = self.dir_model / "model.safetensors.index.json"
                filename = (json.loads(index.read_bytes())["weight_map"][stored_name]
                            if index.is_file() else "model.safetensors")
                shard = self.dir_model / filename
                header, tensors = tensor_header(shard)
                info = tensors[stored_name]
                rows, width = info["shape"]
                if value is not tensor or tuple(tensor.shape) != (rows, width):
                    raise ValueError("Binned embedding is not the original verified tensor")
                dtype = info["dtype"]
                width_bytes = width * DTYPE_BYTES[dtype]
                start = len(header) + info["data_offsets"][0]
                chunks = [partial(load_rows, shard, start + row * width_bytes, min(rows - row, 2048), width, dtype)
                          for row in range(0, rows, 2048)]
                print(f"Streaming token embedding in {len(chunks)} chunks", flush=True)
                yield target, gguf.LazyChunkedTensor(chunks, (rows, width), np.float32)

        converter_class.modify_tensors = modify

    # The converter's probe fingerprint can select qwen35 for an archived qwen2 regex.
    TextModel.get_vocab_base_pre = lambda self, tokenizer: expected_pre
    bounded_embedding(Qwen3_5TextModel, "model.language_model.embed_tokens.weight")
    bounded_embedding(Qwen3Model, "model.embed_tokens.weight")
    sys.argv = [str(source / "convert_hf_to_gguf.py"), str(model), *options]
    native_converter()


if __name__ == "__main__":
    main()
