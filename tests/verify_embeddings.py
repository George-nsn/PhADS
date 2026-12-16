#!/usr/bin/env python3

import argparse
import gc
import sys
from pathlib import Path

import torch

SCRIPT_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import translate_to_embedding as tte


AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"
DEFAULT_LENGTHS = (12, 41, 137, 257)


def make_sequence(length, offset):
    return "".join(AA_ORDER[(index * 7 + offset) % len(AA_ORDER)] for index in range(length))


def parse_args():
    parser = argparse.ArgumentParser(description="Verify real ProtT5 ONNX and ESM2 residue alignment")
    parser.add_argument("--model-root", default=r"D:\models\phads_embeddings")
    parser.add_argument("--device", default="cpu", help="cpu, cuda, cuda:0, or auto")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--esm-layer", type=int, default=30)
    parser.add_argument("--atol", type=float, default=1e-4)
    parser.add_argument("--rtol", type=float, default=1e-4)
    parser.add_argument(
        "--model-kind",
        choices=["both", "prostt5_onnx", "esm2"],
        default="both",
    )
    return parser.parse_args()


def resolve_device(value):
    device = str(value).strip()
    if device.lower() == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device.lower().startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA is not available, but --device={device} was requested")
    return device


def release_model(device):
    tte._GLOBAL_MODEL = None
    tte._GLOBAL_TOKENIZER = None
    tte._GLOBAL_PREDICTOR = None
    tte._GLOBAL_ONNX_SESSION = None
    gc.collect()
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()


def verify_model(model_kind, model_dir, sequences, args):
    expected_dim = 1024 if model_kind == "prostt5_onnx" else 1280
    if model_kind == "prostt5_onnx":
        tte.init_worker(str(model_dir), args.threads, args.device, None, "prostt5_onnx")
    else:
        tte.init_worker(
            str(model_dir),
            args.threads,
            args.device,
            None,
            "esm2",
            esm_layer=args.esm_layer,
        )

    print(f"\n=== {model_kind}: {model_dir} (expected [L, {expected_dim}]) ===")
    single_outputs = []
    for index, sequence in enumerate(sequences):
        embedding, _confidence = tte.embed_batch_core([sequence])[0]
        expected_shape = (len(sequence), expected_dim)
        if tuple(embedding.shape) != expected_shape:
            raise AssertionError(
                f"{model_kind} batch_size=1 sequence {index} shape {tuple(embedding.shape)} != {expected_shape}"
            )
        if not torch.isfinite(embedding).all():
            raise AssertionError(f"{model_kind} batch_size=1 sequence {index} has non-finite values")
        single_outputs.append(embedding.float().cpu())
        print(f"batch_size=1 seq[{index}] L={len(sequence)} shape={tuple(embedding.shape)}")

    batched_outputs = []
    chunk_size = max(1, int(args.batch_size))
    for start in range(0, len(sequences), chunk_size):
        chunk = sequences[start:start + chunk_size]
        outputs = tte.embed_batch_core(chunk)
        if len(outputs) != len(chunk):
            raise AssertionError(f"{model_kind} batch output count changed")
        for offset, (sequence, (embedding, _confidence)) in enumerate(zip(chunk, outputs)):
            index = start + offset
            expected_shape = (len(sequence), expected_dim)
            if tuple(embedding.shape) != expected_shape:
                raise AssertionError(
                    f"{model_kind} batch_size={chunk_size} sequence {index} shape "
                    f"{tuple(embedding.shape)} != {expected_shape}"
                )
            if not torch.isfinite(embedding).all():
                raise AssertionError(f"{model_kind} batch_size={chunk_size} sequence {index} has non-finite values")
            batched_outputs.append(embedding.float().cpu())
            print(f"batch_size={chunk_size} seq[{index}] L={len(sequence)} shape={tuple(embedding.shape)}")

    for index, (single, batched) in enumerate(zip(single_outputs, batched_outputs)):
        max_abs = float((single - batched).abs().max().item())
        max_rel = float(
            ((single - batched).abs() / single.abs().clamp_min(1e-6)).max().item()
        )
        torch.testing.assert_close(batched, single, atol=args.atol, rtol=args.rtol)
        print(
            f"compare seq[{index}] L={len(sequences[index])} "
            f"max_abs={max_abs:.6g} max_rel={max_rel:.6g} OK"
        )
    release_model(args.device)


def main():
    args = parse_args()
    args.device = resolve_device(args.device)
    print(f"Device: {args.device}")
    model_root = Path(args.model_root)
    sequences = [make_sequence(length, offset) for offset, length in enumerate(DEFAULT_LENGTHS)]
    print("Sequences:", [len(sequence) for sequence in sequences])

    models = []
    if args.model_kind in {"both", "prostt5_onnx"}:
        models.append(("prostt5_onnx", model_root / "prot-t5-xl-uniref50-enc-onnx"))
    if args.model_kind in {"both", "esm2"}:
        models.append(("esm2", model_root / "esm2_t33_650M_UR50D"))

    for model_kind, model_dir in models:
        if not model_dir.exists():
            raise FileNotFoundError(f"Model directory not found: {model_dir}")
        verify_model(model_kind, model_dir, sequences, args)
    print("\nAll embedding verification checks passed.")


if __name__ == "__main__":
    main()
