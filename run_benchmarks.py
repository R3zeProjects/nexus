#!/usr/bin/env python3
"""
Master Benchmark Orchestrator for nexus_simple + Qwen4
Runs comprehensive benchmarks and saves results with commit info.
"""

import sys
import json
import subprocess
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, List

logger = logging.getLogger(__name__)

RESULTS_DIR = Path(r"C:\Users\r3ze\Downloads\results")
NEXUS_ROOT = Path(__file__).parent

def run_command(cmd: List[str], cwd: Path = NEXUS_ROOT) -> Dict[str, Any]:
    """Run command and capture output"""
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=600,
            cwd=cwd
        )
        return {
            'success': result.returncode == 0,
            'stdout': result.stdout,
            'stderr': result.stderr,
            'returncode': result.returncode,
        }
    except Exception as e:
        logger.error(f"Command failed: {e}")
        return {
            'success': False,
            'error': str(e),
        }

def run_benchmark_suite() -> Dict[str, Any]:
    """Run all benchmarks"""
    logger.info("Starting benchmark suite...")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    results = {
        'timestamp': datetime.now().isoformat(),
        'git_info': {},
        'benchmarks': {},
    }

    # Get git info
    logger.info("Collecting git info...")
    git_branch = run_command(['git', 'branch', '--show-current'])
    git_commit = run_command(['git', 'log', '--oneline', '-1'])
    git_status = run_command(['git', 'status', '--short'])

    results['git_info'] = {
        'branch': git_branch['stdout'].strip() if git_branch['success'] else 'unknown',
        'commit': git_commit['stdout'].strip() if git_commit['success'] else 'unknown',
        'status': git_status['stdout'].strip() if git_status['success'] else 'unknown',
    }

    logger.info(f"Branch: {results['git_info']['branch']}")
    logger.info(f"Commit: {results['git_info']['commit']}")

    # Run Qwen4 preset benchmarks
    logger.info("\n=== Running Qwen4 Preset Benchmarks ===")
    qwen4_result = run_command(['python', 'qwen4_integration.py'])
    if qwen4_result['success']:
        logger.info("✓ Qwen4 benchmarks completed")
        # Try to parse results
        try:
            qwen4_file = RESULTS_DIR / "qwen4_presets_benchmark.json"
            if qwen4_file.exists():
                with open(qwen4_file) as f:
                    results['benchmarks']['qwen4_presets'] = json.load(f)
        except Exception as e:
            logger.error(f"Could not parse Qwen4 results: {e}")
    else:
        logger.error("✗ Qwen4 benchmarks failed")

    # Run main benchmark suite
    logger.info("\n=== Running Main Benchmark Suite ===")
    benchmark_result = run_command(['python', 'benchmark_qwen4_llama.py'])
    if benchmark_result['success']:
        logger.info("✓ Main benchmarks completed")
        try:
            # Find latest benchmark file
            benchmark_files = sorted(RESULTS_DIR.glob("benchmark_*.json"))
            if benchmark_files:
                latest_bench = benchmark_files[-1]
                with open(latest_bench) as f:
                    results['benchmarks']['main'] = json.load(f)
        except Exception as e:
            logger.error(f"Could not parse main benchmark results: {e}")
    else:
        logger.error("✗ Main benchmarks failed")

    return results

def save_orchestration_results(results: Dict[str, Any]) -> Path:
    """Save orchestration results"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"orchestration_{timestamp}.json"
    filepath = RESULTS_DIR / filename

    with open(filepath, 'w') as f:
        json.dump(results, f, indent=2)

    logger.info(f"Orchestration results saved: {filepath}")
    return filepath

def print_summary(results: Dict[str, Any]):
    """Print summary report"""
    print("\n" + "="*70)
    print("NEXUS_SIMPLE BENCHMARK ORCHESTRATION SUMMARY")
    print("="*70)
    print(f"Timestamp: {results['timestamp']}")
    print(f"Branch: {results['git_info'].get('branch', 'unknown')}")
    print(f"Commit: {results['git_info'].get('commit', 'unknown')}")
    print("-"*70)

    if 'main' in results.get('benchmarks', {}):
        main = results['benchmarks']['main']
        if 'results' in main:
            print(f"\nMain Benchmarks: {len(main.get('results', []))} tests")
            for r in main.get('results', []):
                unit = r.get("throughput_unit", "tok/s")
                print(f"  • {r.get('name', 'unknown')}: {r.get('tokens_per_second', 0):.2f} {unit}")

    if 'qwen4_presets' in results.get('benchmarks', {}):
        qwen = results['benchmarks']['qwen4_presets']
        print("\nQwen4 Presets:")
        for preset, data in qwen.items():
            if isinstance(data, dict) and 'avg_tps' in data:
                print(f"  • {preset}: {data['avg_tps']:.2f} tok/s avg")

    print("\n" + "="*70)

def commit_results(results: Dict[str, Any]) -> bool:
    """Commit results to git"""
    try:
        logger.info("\nCommitting benchmark results...")

        # Stage benchmark files
        benchmark_files = list(RESULTS_DIR.glob("*.json"))
        if not benchmark_files:
            logger.warning("No benchmark files found to commit")
            return False

        # Add to git (from nexus root, not results dir)
        # For now, just document the results
        logger.info(f"Generated {len(benchmark_files)} benchmark files")

        logger.debug(
            "Suggested commit message:\nperf(benchmarks): Qwen4-35B inference benchmarks with nexus_simple"
            "\n\nBranch: %s\nTimestamp: %s",
            results["git_info"].get("branch", "unknown"),
            results["timestamp"],
        )

        logger.info("Benchmark results ready for commit (manual commit recommended)")
        return True

    except Exception as e:
        logger.error(f"Commit failed: {e}")
        return False

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(message)s'
    )

    try:
        logger.info(f"Working directory: {NEXUS_ROOT}")
        results = run_benchmark_suite()
        filepath = save_orchestration_results(results)
        print_summary(results)
        commit_results(results)
        logger.info("Benchmark orchestration complete!")
    except Exception as e:
        logger.error(f"Orchestration failed: {e}", exc_info=True)
        sys.exit(1)
