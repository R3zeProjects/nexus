#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Nexus Simple + llama.cpp - 3GB Environment Diagnostic
Checks CUDA, models, llama.cpp build, and resource configuration.
"""

import json
import logging
import os
import subprocess
import sys
from pathlib import Path
from dataclasses import dataclass
import io

# Fix encoding for Windows terminal
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

logging.basicConfig(
    level=logging.INFO,
    format='%(message)s'
)
logger = logging.getLogger(__name__)


@dataclass
class DiagnosticResult:
    name: str
    status: str  # "✅ PASS", "⚠️  WARN", "❌ FAIL"
    message: str
    value: str = ""


class Diagnostician:
    def __init__(self):
        self.results: list[DiagnosticResult] = []

    def check_cuda(self) -> DiagnosticResult:
        """Check NVIDIA CUDA availability."""
        try:
            output = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv,noheader,nounits"],
                text=True,
                timeout=5
            ).strip()

            if not output:
                return DiagnosticResult("CUDA GPU", "❌ FAIL", "No GPU detected")

            lines = output.split('\n')
            gpu_info = []
            for line in lines:
                parts = [p.strip() for p in line.split(',')]
                if len(parts) >= 3:
                    idx, name, mem = parts[0], parts[1], parts[2]
                    gpu_info.append(f"GPU {idx}: {name} ({float(mem)/1024:.1f}GB)")

            message = "\n    ".join(gpu_info)
            return DiagnosticResult(
                "CUDA GPU",
                "✅ PASS",
                message
            )
        except FileNotFoundError:
            return DiagnosticResult(
                "CUDA GPU",
                "❌ FAIL",
                "nvidia-smi not found. NVIDIA drivers not installed."
            )
        except Exception as e:
            return DiagnosticResult("CUDA GPU", "❌ FAIL", str(e))

    def check_vram(self) -> DiagnosticResult:
        """Check available VRAM."""
        try:
            output = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.free,memory.total", "--format=csv,noheader,nounits"],
                text=True,
                timeout=5
            ).strip()

            free_mb, total_mb = output.split(',')[0].strip(), output.split(',')[1].strip()
            free_gb = float(free_mb) / 1024
            total_gb = float(total_mb) / 1024
            used_pct = 100 * (1 - free_gb / total_gb)

            status = "✅ PASS" if free_gb >= 3.0 else "⚠️  WARN" if free_gb >= 1.5 else "❌ FAIL"
            message = f"Free: {free_gb:.1f}GB / Total: {total_gb:.1f}GB ({used_pct:.0f}% used)"

            return DiagnosticResult("VRAM Available", status, message)
        except Exception as e:
            return DiagnosticResult("VRAM Available", "❌ FAIL", str(e))

    def check_system_ram(self) -> DiagnosticResult:
        """Check system RAM."""
        try:
            if os.name == 'nt':
                result = subprocess.check_output(
                    ["wmic", "OS", "get", "TotalVisibleMemorySize,FreePhysicalMemory", "/format:value"],
                    text=True,
                    timeout=5
                )
                total_kb = None
                avail_kb = None
                for line in result.split('\n'):
                    if 'TotalVisibleMemorySize' in line:
                        total_kb = int(line.split('=')[1].strip())
                    elif 'FreePhysicalMemory' in line:
                        avail_kb = int(line.split('=')[1].strip())

                if total_kb and avail_kb:
                    total_gb = total_kb / (1024 ** 2)
                    avail_gb = avail_kb / (1024 ** 2)
                    used_pct = 100 * (1 - avail_gb / total_gb)
                    status = "✅ PASS" if avail_gb >= 3.0 else "⚠️  WARN"
                    message = f"Free: {avail_gb:.1f}GB / Total: {total_gb:.1f}GB ({used_pct:.0f}% used)"
                    return DiagnosticResult("System RAM", status, message)
        except Exception as e:
            return DiagnosticResult("System RAM", "⚠️  WARN", f"Could not detect: {e}")

    def check_cuda_compute_capability(self) -> DiagnosticResult:
        """Check GPU compute capability."""
        try:
            output = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
                text=True,
                timeout=5
            ).strip().split('\n')[0]

            major = int(output.split('.')[0])
            status = "✅ PASS" if major >= 6 else "⚠️  WARN"
            message = f"Compute Capability {output} {'(Modern GPU)' if major >= 7 else '(Supported but older)'}"

            return DiagnosticResult("GPU Compute Capability", status, message)
        except Exception as e:
            return DiagnosticResult("GPU Compute Capability", "⚠️  WARN", str(e))

    def check_llama_cpp_build(self, llama_root: Path) -> DiagnosticResult:
        """Check if llama.cpp is built."""
        llama_server = llama_root / "build" / "bin" / "llama-server.exe"
        if not llama_server.exists():
            llama_server = llama_root / "build" / "bin" / "llama-server"

        if llama_server.exists():
            size_mb = llama_server.stat().st_size / (1024 ** 2)
            return DiagnosticResult(
                "llama.cpp Build",
                "✅ PASS",
                f"Found at {llama_server.parent} ({size_mb:.1f}MB)"
            )
        else:
            return DiagnosticResult(
                "llama.cpp Build",
                "❌ FAIL",
                f"Not found at {llama_root}/build/bin/"
            )

    def check_models(self, models_dir: Path) -> DiagnosticResult:
        """Check for quantized models."""
        if not models_dir.exists():
            return DiagnosticResult(
                "GGUF Models",
                "⚠️  WARN",
                f"Models directory not found: {models_dir}"
            )

        gguf_files = list(models_dir.glob("*.gguf"))
        if not gguf_files:
            return DiagnosticResult(
                "GGUF Models",
                "⚠️  WARN",
                f"No GGUF files found in {models_dir}"
            )

        suitable = [f for f in gguf_files if any(
            q in f.name.lower() for q in ['q4_k_m', 'q4_k_s', 'q5_k_m', 'q3_k_m']
        )]

        message = f"Found {len(gguf_files)} models ({len(suitable)} suitable):\n    "
        for f in gguf_files[:5]:
            size_gb = f.stat().st_size / (1024 ** 3)
            message += f"\n    • {f.name} ({size_gb:.2f}GB)"
        if len(gguf_files) > 5:
            message += f"\n    ... and {len(gguf_files) - 5} more"

        status = "✅ PASS" if suitable else "⚠️  WARN"
        return DiagnosticResult("GGUF Models", status, message)

    def check_nexus_simple(self, nexus_root: Path) -> DiagnosticResult:
        """Check Nexus Simple installation."""
        init_file = nexus_root / "nexus_simple" / "__init__.py"
        if init_file.exists():
            try:
                # Try importing
                sys.path.insert(0, str(nexus_root))
                import nexus_simple
                version = getattr(nexus_simple, '__version__', 'unknown')
                return DiagnosticResult(
                    "Nexus Simple",
                    "✅ PASS",
                    f"Installed (v{version})"
                )
            except Exception as e:
                return DiagnosticResult(
                    "Nexus Simple",
                    "⚠️  WARN",
                    f"Found but import failed: {e}"
                )
        else:
            return DiagnosticResult(
                "Nexus Simple",
                "❌ FAIL",
                f"Not found at {nexus_root}"
            )

    def check_torch_cuda(self) -> DiagnosticResult:
        """Check PyTorch with CUDA support."""
        try:
            import torch
            if torch.cuda.is_available():
                device_name = torch.cuda.get_device_name(0)
                total = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
                return DiagnosticResult(
                    "PyTorch CUDA",
                    "✅ PASS",
                    f"{device_name} ({total:.1f}GB)"
                )
            else:
                return DiagnosticResult(
                    "PyTorch CUDA",
                    "❌ FAIL",
                    "PyTorch installed but CUDA not available"
                )
        except ImportError:
            return DiagnosticResult(
                "PyTorch CUDA",
                "⚠️  WARN",
                "PyTorch not installed"
            )
        except Exception as e:
            return DiagnosticResult("PyTorch CUDA", "⚠️  WARN", str(e))

    def run_all(self, llama_root: Path, nexus_root: Path, models_dir: Path) -> None:
        """Run all diagnostics."""
        self.results = [
            self.check_cuda(),
            self.check_vram(),
            self.check_system_ram(),
            self.check_cuda_compute_capability(),
            self.check_torch_cuda(),
            self.check_llama_cpp_build(llama_root),
            self.check_models(models_dir),
            self.check_nexus_simple(nexus_root),
        ]

    def print_report(self) -> None:
        """Print diagnostic report."""
        print("\n" + "=" * 70)
        print("NEXUS SIMPLE + LLAMA.CPP - 3GB ENVIRONMENT DIAGNOSTIC")
        print("=" * 70 + "\n")

        # Group by status
        passes = [r for r in self.results if "✅" in r.status]
        warnings = [r for r in self.results if "⚠️" in r.status]
        failures = [r for r in self.results if "❌" in r.status]

        # Print results
        for result in self.results:
            print(f"{result.status} {result.name}")
            for line in result.message.split('\n'):
                if line.strip():
                    print(f"    {line}")
            print()

        # Summary
        print("=" * 70)
        print(f"Summary: {len(passes)} ✅  {len(warnings)} ⚠️  {len(failures)} ❌")
        print("=" * 70 + "\n")

        # Recommendations
        if failures or (warnings and len(passes) < 6):
            print("⚠️  ISSUES DETECTED:\n")
            if failures:
                print("CRITICAL:")
                for r in failures:
                    print(f"  • {r.name}: {r.message.split(chr(10))[0]}")
                print()

            if warnings:
                print("WARNINGS:")
                for r in warnings:
                    print(f"  • {r.name}: {r.message.split(chr(10))[0]}")
                print()

            print("NEXT STEPS:")
            if any("Build" in r.name for r in failures):
                print("  1. Build llama.cpp:")
                print("     cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON")
                print("     cmake --build build --config Release --parallel 4\n")
            if any("Models" in r.name for r in failures or warnings):
                print("  2. Download GGUF models from HuggingFace:")
                print("     mkdir -p models")
                print("     # Download Qwen2-1.5B-Q5_K_M or similar\n")
            if any("Nexus" in r.name for r in failures):
                print("  3. Install Nexus Simple:")
                print("     cd nexus-simple")
                print("     pip install -e .\n")
        else:
            print("✅ ALL CHECKS PASSED!\n")
            print("NEXT STEPS:")
            print("  1. Launch llama-server:")
            print("     ./launch_llama_3gb.bat\n")
            print("  2. Run Nexus inference example:")
            print("     python nexus_inference_example.py\n")
            print("  3. Monitor performance:")
            print("     nvidia-smi -l 1  # In another terminal\n")

        print("=" * 70)


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Diagnostic check for 3GB Nexus+llama.cpp setup")
    parser.add_argument(
        "--llama-root",
        type=Path,
        default=Path("C:/Users/r3ze/Desktop/llama.cpp-master"),
        help="Path to llama.cpp source"
    )
    parser.add_argument(
        "--nexus-root",
        type=Path,
        default=Path("C:/Users/r3ze/Downloads/nexus-simple"),
        help="Path to nexus-simple source"
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=Path("./models"),
        help="Path to GGUF models directory"
    )

    args = parser.parse_args()

    diag = Diagnostician()
    diag.run_all(args.llama_root, args.nexus_root, args.models_dir)
    diag.print_report()

    return 0 if not any("❌" in r.status for r in diag.results) else 1


if __name__ == "__main__":
    sys.exit(main())
