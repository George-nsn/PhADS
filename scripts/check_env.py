#!/usr/bin/env python3
"""Check PHADS Python dependencies, ONNX/CUDA providers, and external CLIs."""

import argparse
import importlib
import os
import shlex
import shutil
import subprocess
import sys


def _looks_like_text(text: str) -> bool:
    """Return True when decoded characters look like ordinary console text."""
    for ch in text:
        code = ord(ch)
        if ch in "\r\n\t" or 0x20 <= code <= 0x7E:
            continue
        if 0x4E00 <= code <= 0x9FFF:  # CJK unified ideographs
            continue
        if 0x3000 <= code <= 0x303F:  # CJK punctuation
            continue
        if 0xFF00 <= code <= 0xFFEF:  # fullwidth forms
            continue
        if code in (0x2013, 0x2014, 0x2018, 0x2019, 0x201C, 0x201D, 0x2026):
            continue
        return False
    return True


def decode_process_output(raw: bytes) -> str:
    """Decode wsl.exe output (UTF-16LE -> UTF-8 -> GBK/CP936), dropping NUL/replacement chars."""
    if not raw:
        return ""
    if raw.startswith(b"\xff\xfe"):
        text = raw[2:].decode("utf-16-le", errors="replace")
    elif raw.startswith(b"\xfe\xff"):
        text = raw[2:].decode("utf-16-be", errors="replace")
    elif raw.startswith(b"\xef\xbb\xbf"):
        text = raw.decode("utf-8-sig", errors="replace")
    elif b"\x00" in raw and len(raw) % 2 == 0:
        text = raw.decode("utf-16-le", errors="replace")
    else:
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            text = None
            if len(raw) % 2 == 0:
                utf16_text = raw.decode("utf-16-le", errors="replace")
                if "\ufffd" not in utf16_text and _looks_like_text(utf16_text):
                    text = utf16_text
            if text is None:
                for encoding in ("gbk", "cp936"):
                    try:
                        gbk_text = raw.decode(encoding)
                    except UnicodeDecodeError:
                        continue
                    if _looks_like_text(gbk_text):
                        text = gbk_text
                        break
            if text is None:
                text = raw.decode("utf-8", errors="replace")
    return text.replace("\x00", "").replace("\ufffd", "").replace("\ufeff", "")


def configure_safe_console() -> None:
    """Make stdout/stderr tolerant of characters the active console code page cannot encode."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(errors="replace")
            except (AttributeError, OSError, ValueError):
                pass


def safe_print(message: object) -> None:
    text = str(message)
    try:
        print(text)
    except UnicodeEncodeError:
        encoding = getattr(sys.stdout, "encoding", None) or "ascii"
        fallback = text.encode(encoding, errors="replace").decode(encoding, "replace")
        print(fallback)


COMMON_IMPORTS = [
    "numpy",
    "pandas",
    "scipy",
    "sklearn",
    "matplotlib",
    "yaml",
    "requests",
    "tqdm",
]
DEEP_IMPORTS = [
    "torch",
    "transformers",
    "sentencepiece",
    "safetensors",
    "huggingface_hub",
    "onnxruntime",
]
GENOME_IMPORTS = ["Bio", "pyrodigal", "pyrodigal_gv"]


def parse_args():
    parser = argparse.ArgumentParser(description="PHADS environment self-check")
    parser.add_argument("--profile", choices=["protein", "genome", "foldseek", "all"], default="all")
    parser.add_argument("--backend", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--hmmscan", dest="hmmscan_path", default="", help="Optional hmmscan executable or WSL UNC path")
    parser.add_argument("--foldseek", dest="foldseek_path", default="", help="Optional foldseek executable or WSL UNC path")
    return parser.parse_args()


def check_import(module_name):
    try:
        module = importlib.import_module(module_name)
    except Exception as exc:
        return False, f"{module_name}: import failed: {exc}"
    version = getattr(module, "__version__", "")
    return True, f"{module_name}: {version or 'ok'}"


def parse_wsl_unc_path(value):
    normalized = str(value).replace("/", "\\")
    lowered = normalized.lower()
    for prefix in ("\\\\wsl$\\", "\\\\wsl.localhost\\"):
        if lowered.startswith(prefix):
            remainder = normalized[len(prefix):].lstrip("\\")
            parts = remainder.split("\\", 1)
            if len(parts) == 2 and parts[0] and parts[1]:
                return parts[0], "/" + parts[1].replace("\\", "/")
    return None, None


def locate_executable(name, explicit_path=""):
    candidate = explicit_path.strip() if explicit_path else name
    distro, linux_path = parse_wsl_unc_path(candidate)
    if linux_path:
        wsl_exe = shutil.which("wsl.exe")
        if not wsl_exe:
            return None, f"WSL path specified but wsl.exe is unavailable: {candidate}"
        return {"kind": "wsl", "wsl": wsl_exe, "distro": distro, "path": linux_path}, ""
    if os.name == "nt" and explicit_path.strip().startswith("/"):
        wsl_exe = shutil.which("wsl.exe")
        if not wsl_exe:
            return None, f"WSL path specified but wsl.exe is unavailable: {candidate}"
        return {"kind": "wsl", "wsl": wsl_exe, "distro": "", "path": explicit_path.strip()}, ""

    resolved = None
    if explicit_path:
        expanded = os.path.expandvars(os.path.expanduser(explicit_path))
        resolved = expanded if os.path.exists(expanded) else shutil.which(expanded)
    else:
        resolved = shutil.which(name)
    if resolved:
        return {"kind": "native", "path": resolved}, ""

    if os.name == "nt":
        wsl_exe = shutil.which("wsl.exe")
        if wsl_exe:
            try:
                result = subprocess.run(
                    [wsl_exe, "-e", "sh", "-lc", f"command -v {shlex.quote(name)}"],
                    capture_output=True,
                    timeout=10,
                )
            except (OSError, subprocess.SubprocessError) as exc:
                return None, f"{name} not found on Windows PATH; WSL lookup failed: {exc}"
            stdout_text = decode_process_output(result.stdout or b"")
            stderr_text = decode_process_output(result.stderr or b"")
            lines = [line.strip() for line in stdout_text.splitlines() if line.strip().startswith("/")]
            if result.returncode == 0 and lines:
                return {"kind": "wsl", "wsl": wsl_exe, "distro": "", "path": lines[0]}, ""
            detail = (stderr_text or stdout_text).strip().replace("\r", " ").replace("\n", " ")
            return None, f"{name} not found on Windows PATH or default WSL ({detail[:160]})"
    return None, f"{name} not found in PATH"


def verify_cli(name, explicit_path, command_args):
    descriptor, detail = locate_executable(name, explicit_path)
    if descriptor is None:
        return False, detail
    attempts = []
    for args in command_args:
        if descriptor["kind"] == "native":
            command = [descriptor["path"], *args]
        else:
            command = [descriptor["wsl"]]
            if descriptor.get("distro"):
                command.extend(["-d", descriptor["distro"]])
            command.extend(["-e", descriptor["path"], *args])
        try:
            result = subprocess.run(
                command,
                capture_output=True,
                timeout=20,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            attempts.append(f"{' '.join(args)}: {exc}")
            continue
        if result.returncode == 0:
            location = descriptor["path"]
            if descriptor["kind"] == "wsl" and descriptor.get("distro"):
                location = f"{descriptor['distro']}:{location}"
            return True, f"{name}: {location} ({' '.join(args)})"
        attempts.append(f"{' '.join(args)} rc={result.returncode}")
    return False, f"{name} located at {descriptor['path']} but execution check failed: {'; '.join(attempts)}"


def check_onnx_and_cuda(requested_backend):
    checks = []
    try:
        import onnxruntime as ort
        providers = list(ort.get_available_providers())
    except Exception as exc:
        return [(False, f"onnxruntime providers: import failed: {exc}")]

    checks.append((True, f"ONNX Runtime providers: {', '.join(providers) or 'none'}"))
    cuda_available = False
    try:
        import torch
        cuda_available = bool(torch.cuda.is_available())
        if cuda_available:
            device_count = torch.cuda.device_count()
            device_name = torch.cuda.get_device_name(0) if device_count else "unknown"
            checks.append((True, f"CUDA available: yes ({device_count} device(s), {device_name})"))
        else:
            checks.append((True, "CUDA available: no"))
    except Exception as exc:
        checks.append((False, f"CUDA availability: torch import failed: {exc}"))

    cpu_provider = "CPUExecutionProvider" in providers
    cuda_provider = "CUDAExecutionProvider" in providers
    failures = []
    if requested_backend == "cuda":
        if not cuda_available:
            failures.append("backend=cuda requested but torch.cuda.is_available() is False")
        if not cuda_provider:
            failures.append("backend=cuda requested but CUDAExecutionProvider is unavailable")
        selected = "cuda"
    elif requested_backend == "cpu":
        if not cpu_provider:
            failures.append("backend=cpu requested but CPUExecutionProvider is unavailable")
        selected = "cpu"
    else:
        if cuda_available and cuda_provider:
            selected = "cuda"
        elif cpu_provider:
            selected = "cpu"
        else:
            failures.append("No usable ONNX Runtime provider (need CUDAExecutionProvider or CPUExecutionProvider)")
            selected = "unavailable"
    if failures:
        checks.extend((False, message) for message in failures)
    else:
        checks.append((True, f"Selected backend: {selected} (requested={requested_backend})"))
    return checks


def main():
    configure_safe_console()
    args = parse_args()
    checks = []

    imports = list(COMMON_IMPORTS)
    needs_deep = args.profile in {"protein", "genome", "all"}
    needs_genome = args.profile in {"genome", "all"}
    needs_hmmscan = args.profile in {"protein", "genome", "all"}
    needs_foldseek = args.profile in {"foldseek", "all"}
    if needs_deep:
        imports.extend(DEEP_IMPORTS)
    if needs_genome:
        imports.extend(GENOME_IMPORTS)

    for module_name in imports:
        ok, message = check_import(module_name)
        checks.append((ok, message))

    if needs_deep:
        checks.extend(check_onnx_and_cuda(args.backend))
    else:
        checks.append((True, "ONNX Runtime/CUDA checks skipped for foldseek-only profile"))

    if needs_hmmscan:
        checks.append(verify_cli("hmmscan", args.hmmscan_path, [["-h"], ["--help"]]))
    if needs_foldseek:
        checks.append(verify_cli("foldseek", args.foldseek_path, [["version"], ["--version"], ["-h"]]))

    failed = 0
    for ok, message in checks:
        status = "PASS" if ok else "FAIL"
        if not ok:
            failed += 1
        safe_print(f"[{status}] {message}")
    safe_print(f"Summary: profile={args.profile} backend={args.backend} checks={len(checks)} failed={failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
