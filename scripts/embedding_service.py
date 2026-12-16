#!/usr/bin/env python3
"""Persistent local embedding service for PHADS chunk workflows."""

from __future__ import annotations

import argparse
import csv
import json
import socketserver
import struct
import time
import traceback
from pathlib import Path

import translate_to_embedding as embedding


def parse_args():
    parser = argparse.ArgumentParser(description="Persistent PHADS embedding service")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--ready-file", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--model-kind", required=True, choices=["esm2", "prostt5_onnx"])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--esm-layer", type=int, default=30)
    parser.add_argument("--gpu-batch-size", type=int, default=1)
    parser.add_argument("--gpu-batch-residues", type=int, default=4096)
    parser.add_argument("--cnn-weights", default="")
    parser.add_argument("--esm-early-stop", action="store_true")
    return parser.parse_args()


def recv_exact(sock, size):
    chunks = []
    remaining = size
    while remaining:
        chunk = sock.recv(remaining)
        if not chunk:
            raise ConnectionError("Connection closed before the full message was received")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def recv_json(sock):
    size = struct.unpack("!I", recv_exact(sock, 4))[0]
    return json.loads(recv_exact(sock, size).decode("utf-8"))


def send_json(sock, payload):
    encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    sock.sendall(struct.pack("!I", len(encoded)) + encoded)


def process_fasta(input_path: Path, output_path: Path, batch_size: int, batch_residues: int):
    output_path.mkdir(parents=True, exist_ok=True)
    sequences = embedding.read_fasta_file(input_path)
    if not sequences:
        raise ValueError(f"No FASTA records found: {input_path}")

    jobs = [(seq_id, sequence, str(output_path)) for seq_id, sequence in sequences.items()]
    results = embedding.process_gpu_jobs(
        jobs,
        batch_size,
        batch_residues,
        f"Embedding {input_path.name}",
    )
    by_id = {row["seq_id"]: row for row in results}
    summary_path = output_path / "summary.csv"
    checkpoint_path = output_path / "checkpoint.idx"
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["seq_id", "seq_len", "avg_conf", "emb_file"])
        writer.writeheader()
        for seq_id in sequences:
            writer.writerow(by_id[seq_id])
    checkpoint_path.write_text("".join(f"{seq_id}\n" for seq_id in sequences), encoding="utf-8")
    return len(sequences)


class EmbeddingHandler(socketserver.BaseRequestHandler):
    def handle(self):
        request = recv_json(self.request)
        action = request.get("action", "embed")
        if action == "ping":
            send_json(self.request, {"ok": True, "model_kind": self.server.model_kind})
            return
        if action == "shutdown":
            send_json(self.request, {"ok": True})
            self.server.shutdown_requested = True
            return
        if action != "embed":
            send_json(self.request, {"ok": False, "error": f"Unknown action: {action}"})
            return

        started = time.time()
        try:
            count = process_fasta(
                Path(request["input_fasta"]),
                Path(request["output_dir"]),
                int(request.get("gpu_batch_size", self.server.gpu_batch_size)),
                int(request.get("gpu_batch_residues", self.server.gpu_batch_residues)),
            )
            send_json(self.request, {
                "ok": True,
                "count": count,
                "elapsed_seconds": time.time() - started,
                "model_kind": self.server.model_kind,
            })
        except Exception as exc:
            send_json(self.request, {
                "ok": False,
                "error": str(exc),
                "traceback": traceback.format_exc(),
            })


class EmbeddingServer(socketserver.TCPServer):
    allow_reuse_address = True


def main():
    args = parse_args()
    embedding.init_worker(
        args.model_path,
        1,
        args.device,
        args.cnn_weights,
        args.model_kind,
        args.esm_layer,
        args.esm_early_stop,
    )

    with EmbeddingServer((args.host, args.port), EmbeddingHandler) as server:
        server.model_kind = args.model_kind
        server.gpu_batch_size = args.gpu_batch_size
        server.gpu_batch_residues = args.gpu_batch_residues
        server.shutdown_requested = False
        Path(args.ready_file).write_text(json.dumps({
            "host": args.host,
            "port": args.port,
            "model_kind": args.model_kind,
            "pid": __import__("os").getpid(),
        }, indent=2) + "\n", encoding="utf-8")
        while not server.shutdown_requested:
            server.handle_request()


if __name__ == "__main__":
    main()