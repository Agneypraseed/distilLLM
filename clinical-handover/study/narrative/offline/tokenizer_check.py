"""Verify the archived tokenizer against pinned native llama.cpp token IDs."""

import argparse
import ast
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import unicodedata


QWEN2_REGEX = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|"
    r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
QWEN35_REGEX = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}|"
    r" ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


def pre_tokenizer(raw):
    sequence = raw["pre_tokenizer"]
    parts = sequence.get("pretokenizers", [])
    if raw["model"]["type"] != "BPE" or sequence.get("type") != "Sequence" or len(parts) != 2:
        raise ValueError("Unsupported archived tokenizer structure")
    split, bytelevel = parts
    if (split.get("type"), split.get("behavior"), split.get("invert")) != ("Split", "Isolated", False) or (
        bytelevel.get("type"), bytelevel.get("add_prefix_space"), bytelevel.get("use_regex")
    ) != ("ByteLevel", False, False):
        raise ValueError("Unsupported archived pre-tokenizer sequence")
    pattern = split.get("pattern", {}).get("Regex")
    result = {QWEN2_REGEX: "qwen2", QWEN35_REGEX: "qwen35"}.get(pattern)
    if result is None or raw.get("normalizer") not in (None, {"type": "NFC"}):
        raise ValueError("No verified native equivalent for this checkpoint's BPE or normalizer")
    return result


def messages_for(row, system):
    messages = row.get("messages")
    if not isinstance(messages, list) or any(not isinstance(item, dict) for item in messages):
        raise ValueError("A benchmark row must contain chat messages")
    roles = [item.get("role") for item in messages]
    if roles not in (["user"], ["user", "assistant"], ["system", "user"], ["system", "user", "assistant"]):
        raise ValueError("Expected one user note and an optional system prompt and reference")
    if roles[0] == "system" and messages[0].get("content") != system:
        raise ValueError("A case system prompt differs from the native task descriptor")
    note = messages[roles.index("user")].get("content")
    if not isinstance(note, str) or not note.strip():
        raise ValueError("An input note is empty or has an unsupported format")
    return [{"role": "system", "content": system}, {"role": "user", "content": note}]


def probe_rows(path, system):
    if path is None:
        return []
    result = []
    seen = set()
    for line_number, line in enumerate(path.read_bytes().splitlines(), 1):
        row = json.loads(line)
        case_id = row.get("case_id", f"row-{line_number:03}")
        if not isinstance(case_id, str) or not case_id or case_id in seen:
            raise ValueError("Invalid or duplicate case ID in benchmark JSONL")
        seen.add(case_id)
        result.append((case_id, messages_for(row, system)))
    if not result:
        raise ValueError("No case rows supplied")
    return result


def tokenize(native, gguf, probes, separator, separator_id):
    run = subprocess.run([str(native), "-m", str(gguf), "--stdin", "--no-escape", "--no-bos",
                          "--ids", "--offline"], input=separator.join(probes).encode("utf-8"),
                         capture_output=True, timeout=180)
    if run.returncode != 0:
        raise ValueError("The pinned tokenizer could not read the GGUF")
    ids = ast.literal_eval(run.stdout.decode("ascii").strip())
    groups = [[]]
    for token in ids:
        if token == separator_id:
            groups.append([])
        else:
            groups[-1].append(token)
    if len(groups) != len(probes):
        raise ValueError("Could not isolate tokenizer probe spans")
    return groups


def token_hash(ids):
    return hashlib.sha256(struct.pack("<" + "I" * len(ids), *ids)).hexdigest()


def check_gguf(gguf, *, adapter, native, llama_source, descriptor, probes_file, expected_architecture,
               quantized=False):
    sys.path.insert(0, str(llama_source / "gguf-py"))
    from gguf import GGMLQuantizationType, GGUFReader, LlamaFileType, TokenType
    from tokenizers import Tokenizer
    from transformers import AutoTokenizer

    tokenizer_path = adapter / "tokenizer.json"
    trained = json.loads(tokenizer_path.read_bytes())
    raw = Tokenizer.from_file(str(tokenizer_path))
    hf = AutoTokenizer.from_pretrained(adapter, use_fast=True, local_files_only=True)
    metadata = GGUFReader(gguf)

    def field(key):
        entry = metadata.get_field(key)
        return None if entry is None else entry.contents()

    architecture = field("general.architecture")
    archive_pre = pre_tokenizer(trained)
    template = (adapter / "chat_template.jinja").read_bytes()
    if (architecture != expected_architecture or field("tokenizer.ggml.pre") != archive_pre
            or field("tokenizer.ggml.model") != "gpt2" or field("tokenizer.chat_template").encode("utf-8") != template):
        raise ValueError("GGUF architecture, pre-tokenizer or Jinja does not match the checkpoint")
    padded_vocab, types = (field("tokenizer.ggml." + key) for key in ("tokens", "token_type"))
    vocab, added = trained["model"]["vocab"], trained["added_tokens"]
    for token, token_id in vocab.items():
        if token_id >= len(padded_vocab) or padded_vocab[token_id] != token or types[token_id] != TokenType.NORMAL:
            raise ValueError(f"GGUF differs at trained vocabulary ID {token_id}")
    for token in added:
        token_id = token["id"]
        allowed_types = {TokenType.CONTROL} if token["special"] else {TokenType.CONTROL, TokenType.USER_DEFINED}
        if token_id >= len(padded_vocab) or padded_vocab[token_id] != token["content"] or types[token_id] not in allowed_types:
            raise ValueError(f"GGUF differs at trained added token ID {token_id}")
    merges = [" ".join(merge) if isinstance(merge, list) else merge for merge in trained["model"]["merges"]]
    if field("tokenizer.ggml.merges") != merges:
        raise ValueError("The GGUF changed the trained BPE merge order")
    for name, attr in (("bos", "bos"), ("eos", "eos"), ("padding", "pad")):
        if field(f"tokenizer.ggml.{name}_token_id") != getattr(hf, f"{attr}_token_id"):
            raise ValueError(f"The trained {name} token differs in the GGUF")
    if any(field("tokenizer.ggml." + flag) for flag in ("add_bos_token", "add_eos_token")):
        raise ValueError("The GGUF adds tokens outside the archived Jinja")
    normal = {
        "clinical": "No chest pain; BP 120/80 mmHg. SpO2 97% on room air.",
        "case": "isn't CAN'T shouldn't we're",
        "spacing": "  \tA\n\nNext .  ",
        "units": "q6h × 3; HR 82/min; 0.5 mg; 20–30 °C; 4.2 mmol/L",
        "nfc_latin": "À 11 h, café; SpO₂ 94 %. Herzfrequenz 84/min.",
        "json": '{"paragraphs":[{"text":"No fever was reported.","sources":[1]}]}',
    }
    descriptors = json.loads(descriptor.read_bytes())
    system = descriptors["task_description"]
    cases = probe_rows(probes_file, system)
    sample = "[1] Dizziness is reported.\n[2] Pulse 96/min, recorded by the nurse."
    normal["template_example"] = hf.apply_chat_template(
        messages_for({"messages": [{"role": "user", "content": sample}]}, system),
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    for case_id, messages in cases:
        normal["prompt:" + case_id] = hf.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                            enable_thinking=False)
    diagnostic = {"decomposed_unicode": "cafe\u0301; A\u030a; e\u0334x; q\u0316z",
                  "multilingual": "Strauß 中文 नमस्ते فحص β₂"}
    patterns = {**normal, **diagnostic}
    separator = next((token for token in added if token["special"] and token["content"] and all(
        token["content"] not in text for text in patterns.values())), None)
    if separator is None:
        raise ValueError("No safe delimiter for native probe runs")
    required = set(normal)
    for token in added:
        if token != separator:
            name = f"added:{token['id']}"
            patterns[name] = token["content"]
            required.add(name)
    actual = tokenize(native, gguf, list(patterns.values()), separator["content"], separator["id"])
    checks = {}
    for (name, text), ids in zip(patterns.items(), actual, strict=True):
        archive_ids = raw.encode(text, add_special_tokens=False).ids
        hf_ids = hf.encode(text, add_special_tokens=False)
        match = archive_ids == hf_ids == ids
        checks[name] = {"match": match, "required": name in required, "tokens": len(ids),
                        "nfc": unicodedata.is_normalized("NFC", text),
                        "token_ids_sha256": token_hash(ids), "utf8_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()}
        if not match and name in required:
            raise ValueError(f"Native tokenizer differs from the checkpoint on required probe {name}")
    if quantized:
        if field("general.file_type") != LlamaFileType.MOSTLY_Q4_K_M or not any(
            tensor.tensor_type == GGMLQuantizationType.Q4_K for tensor in metadata.tensors
        ):
            raise ValueError("Expected a Q4_K_M model with actual 4-bit tensors")
        embedding = next((t for t in metadata.tensors if t.name == "token_embd.weight"), None)
        if embedding is None or int(embedding.shape[-1]) != len(padded_vocab):
            raise ValueError("GGUF embedding rows do not match the trained tokenizer")
    return {"runtime_pre_tokenizer": archive_pre, "trained_normalizer": trained.get("normalizer"),
            "matched_vocab_ids": len(vocab), "matched_added_ids": len(added), "matched_merges": len(merges),
            "padded_vocab_size": len(padded_vocab), "required_probe_count": len(required), "probes": checks,
            "template_sha256": hashlib.sha256(template).hexdigest(),
            "probe_cases_sha256": None if probes_file is None else hashlib.sha256(probes_file.read_bytes()).hexdigest()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("gguf", "adapter", "native", "llama-source", "descriptor", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--expected-architecture", required=True)
    parser.add_argument("--probes-file", type=Path)
    parser.add_argument("--quantized", action="store_true")
    args = vars(parser.parse_args())
    out = args.pop("out")
    result = check_gguf(**args)
    with out.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
