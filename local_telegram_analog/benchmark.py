#!/usr/bin/env python3
"""
Benchmark script for Local Telegram Analog
Measures: cold start, warm inference, memory usage, context window, forgetting rate
"""

import time
import json
import psutil
import subprocess
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass, asdict
from typing import List, Dict, Any
import requests
import statistics

BASE_URL = "http://127.0.0.1:5000"
RESULTS_DIR = Path(r"C:\Users\r3ze\Downloads\results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

@dataclass
class BenchmarkResult:
    """Single benchmark result"""
    name: str
    duration_ms: float
    tokens_in: int
    tokens_out: int
    tokens_per_second: float
    memory_mb: float
    vram_mb: float
    status: str
    details: Dict[str, Any]

@dataclass
class BenchmarkSuite:
    """Complete benchmark suite results"""
    timestamp: str
    total_duration_sec: float
    results: List[BenchmarkResult]
    summary: Dict[str, float]

class LocalTelegramBenchmarker:
    """Benchmark Local Telegram Analog"""

    def __init__(self, base_url: str = BASE_URL):
        self.base_url = base_url
        self.results: List[BenchmarkResult] = []
        self.process = psutil.Process()

    def run_all_benchmarks(self) -> BenchmarkSuite:
        """Run complete benchmark suite"""
        start_time = time.time()
        timestamp = datetime.now().isoformat()

        print("="*70)
        print("LOCAL TELEGRAM ANALOG - BENCHMARK SUITE")
        print("="*70)
        print(f"Started: {timestamp}")
        print()

        # 1. Cold start test
        self.test_cold_start()

        # 2. Warm inference test
        self.test_warm_inference()

        # 3. Memory usage test
        self.test_memory_usage()

        # 4. Context window test
        self.test_context_window()

        # 5. Forgetting rate test
        self.test_forgetting_rate()

        # 6. Batch messages test
        self.test_batch_messages()

        # Calculate summary
        total_duration = time.time() - start_time
        summary = self.calculate_summary()

        suite = BenchmarkSuite(
            timestamp=timestamp,
            total_duration_sec=total_duration,
            results=self.results,
            summary=summary,
        )

        return suite

    def test_cold_start(self):
        """Test cold start performance"""
        print("[1/6] Testing Cold Start...")

        start_time = time.time()
        try:
            # Send first message (cold start includes model loading)
            response = requests.post(
                f"{self.base_url}/api/chat",
                json={
                    'message': 'Hello, what is 2+2?',
                    'user_id': 'cold_start_test',
                    'session_id': f'cold_{int(time.time())}'
                },
                timeout=60
            )

            duration_ms = (time.time() - start_time) * 1000

            if response.status_code == 200:
                data = response.json()
                result = BenchmarkResult(
                    name="Cold Start",
                    duration_ms=duration_ms,
                    tokens_in=data.get('tokens_in', 0),
                    tokens_out=data.get('tokens_out', 0),
                    tokens_per_second=(data.get('tokens_out', 0) / (duration_ms / 1000)) if duration_ms > 0 else 0,
                    memory_mb=self.process.memory_info().rss / (1024*1024),
                    vram_mb=0,  # Need to query system
                    status="PASS",
                    details={'response_time_ms': data.get('response_time_ms', 0)},
                )
            else:
                result = BenchmarkResult(
                    name="Cold Start",
                    duration_ms=duration_ms,
                    tokens_in=0,
                    tokens_out=0,
                    tokens_per_second=0,
                    memory_mb=self.process.memory_info().rss / (1024*1024),
                    vram_mb=0,
                    status="FAIL",
                    details={'error': response.text},
                )

        except Exception as e:
            duration_ms = (time.time() - start_time) * 1000
            result = BenchmarkResult(
                name="Cold Start",
                duration_ms=duration_ms,
                tokens_in=0,
                tokens_out=0,
                tokens_per_second=0,
                memory_mb=self.process.memory_info().rss / (1024*1024),
                vram_mb=0,
                status="ERROR",
                details={'error': str(e)},
            )

        self.results.append(result)
        print(f"  Duration: {duration_ms:.1f}ms | Status: {result.status}")
        print()

    def test_warm_inference(self):
        """Test warm inference performance (multiple messages)"""
        print("[2/6] Testing Warm Inference...")

        test_messages = [
            "What is the capital of France?",
            "Explain quantum computing briefly.",
            "Write a haiku about programming.",
            "What are the benefits of Python?",
            "How does machine learning work?",
        ]

        warm_results = []

        for i, message in enumerate(test_messages, 1):
            start_time = time.time()
            try:
                response = requests.post(
                    f"{self.base_url}/api/chat",
                    json={
                        'message': message,
                        'user_id': 'warm_test',
                        'session_id': 'warm_session'
                    },
                    timeout=30
                )

                duration_ms = (time.time() - start_time) * 1000

                if response.status_code == 200:
                    data = response.json()
                    warm_results.append({
                        'message': message,
                        'duration_ms': duration_ms,
                        'tokens_in': data.get('tokens_in', 0),
                        'tokens_out': data.get('tokens_out', 0),
                        'tokens_per_second': (data.get('tokens_out', 0) / (duration_ms / 1000)) if duration_ms > 0 else 0,
                        'status': 'PASS',
                    })
                else:
                    warm_results.append({
                        'message': message,
                        'duration_ms': duration_ms,
                        'status': 'FAIL',
                        'error': response.text,
                    })

            except Exception as e:
                duration_ms = (time.time() - start_time) * 1000
                warm_results.append({
                    'message': message,
                    'duration_ms': duration_ms,
                    'status': 'ERROR',
                    'error': str(e),
                })

        # Calculate averages
        successful = [r for r in warm_results if r['status'] == 'PASS']
        if successful:
            avg_duration = statistics.mean([r['duration_ms'] for r in successful])
            avg_tps = statistics.mean([r['tokens_per_second'] for r in successful])
            total_tokens_out = sum([r['tokens_out'] for r in successful])

            result = BenchmarkResult(
                name="Warm Inference (5 messages)",
                duration_ms=avg_duration,
                tokens_in=sum([r.get('tokens_in', 0) for r in successful]),
                tokens_out=total_tokens_out,
                tokens_per_second=avg_tps,
                memory_mb=self.process.memory_info().rss / (1024*1024),
                vram_mb=0,
                status="PASS" if len(successful) == len(test_messages) else "PARTIAL",
                details={
                    'messages_tested': len(test_messages),
                    'messages_passed': len(successful),
                    'individual_results': warm_results,
                },
            )
        else:
            result = BenchmarkResult(
                name="Warm Inference (5 messages)",
                duration_ms=0,
                tokens_in=0,
                tokens_out=0,
                tokens_per_second=0,
                memory_mb=self.process.memory_info().rss / (1024*1024),
                vram_mb=0,
                status="FAIL",
                details={'error': 'All messages failed'},
            )

        self.results.append(result)
        print(f"  Avg Duration: {result.duration_ms:.1f}ms | TPS: {result.tokens_per_second:.1f} | Status: {result.status}")
        print()

    def test_memory_usage(self):
        """Test memory usage during operation"""
        print("[3/6] Testing Memory Usage...")

        # Get baseline memory
        baseline_ram = self.process.memory_info().rss / (1024*1024)

        # Send several messages to simulate load
        messages = [
            "Tell me a story about a dragon.",
            "What is the meaning of life?",
            "Explain photosynthesis.",
            "Write code to sort an array.",
            "What are the planets in our solar system?",
        ]

        peak_memory = baseline_ram
        memory_samples = []

        for message in messages:
            try:
                requests.post(
                    f"{self.base_url}/api/chat",
                    json={
                        'message': message,
                        'user_id': 'memory_test',
                        'session_id': 'memory_session'
                    },
                    timeout=30
                )

                # Sample memory after each message
                current_memory = self.process.memory_info().rss / (1024*1024)
                memory_samples.append(current_memory)
                peak_memory = max(peak_memory, current_memory)

            except Exception as e:
                print(f"  Warning: Memory test message failed: {e}")

        memory_increase = peak_memory - baseline_ram
        avg_memory = statistics.mean(memory_samples) if memory_samples else baseline_ram

        result = BenchmarkResult(
            name="Memory Usage",
            duration_ms=0,
            tokens_in=0,
            tokens_out=0,
            tokens_per_second=0,
            memory_mb=peak_memory,
            vram_mb=0,
            status="PASS",
            details={
                'baseline_ram_mb': baseline_ram,
                'peak_ram_mb': peak_memory,
                'memory_increase_mb': memory_increase,
                'avg_ram_mb': avg_memory,
                'memory_samples': memory_samples,
            },
        )

        self.results.append(result)
        print(f"  Baseline: {baseline_ram:.1f}MB | Peak: {peak_memory:.1f}MB | Increase: {memory_increase:.1f}MB")
        print()

    def test_context_window(self):
        """Test context window capacity"""
        print("[4/6] Testing Context Window...")

        # Send messages with increasing context
        context_messages = [
            "My name is Alice.",
            "I live in Paris.",
            "I work as a software engineer.",
            "I like Python programming.",
            "What is my name and where do I live?",  # Should recall from context
        ]

        context_results = []

        for message in context_messages:
            start_time = time.time()
            try:
                response = requests.post(
                    f"{self.base_url}/api/chat",
                    json={
                        'message': message,
                        'user_id': 'context_test',
                        'session_id': 'context_session'
                    },
                    timeout=30
                )

                duration_ms = (time.time() - start_time) * 1000

                if response.status_code == 200:
                    data = response.json()
                    context_results.append({
                        'message': message,
                        'response': data.get('response', ''),
                        'duration_ms': duration_ms,
                        'tokens_in': data.get('tokens_in', 0),
                        'tokens_out': data.get('tokens_out', 0),
                        'status': 'PASS',
                    })
                else:
                    context_results.append({
                        'message': message,
                        'status': 'FAIL',
                        'error': response.text,
                    })

            except Exception as e:
                context_results.append({
                    'message': message,
                    'status': 'ERROR',
                    'error': str(e),
                })

        # Check if context was retained (last message should know Alice/Paris)
        successful = [r for r in context_results if r['status'] == 'PASS']
        context_recalled = False

        if len(successful) >= 5:
            last_response = successful[-1].get('response', '').lower()
            context_recalled = 'alice' in last_response and 'paris' in last_response

        result = BenchmarkResult(
            name="Context Window & Recall",
            duration_ms=statistics.mean([r.get('duration_ms', 0) for r in successful]) if successful else 0,
            tokens_in=sum([r.get('tokens_in', 0) for r in successful]),
            tokens_out=sum([r.get('tokens_out', 0) for r in successful]),
            tokens_per_second=0,
            memory_mb=self.process.memory_info().rss / (1024*1024),
            vram_mb=0,
            status="PASS" if context_recalled else "PARTIAL",
            details={
                'messages_tested': len(context_messages),
                'messages_passed': len(successful),
                'context_recalled': context_recalled,
                'individual_results': context_results,
            },
        )

        self.results.append(result)
        print(f"  Context recalled: {context_recalled} | Status: {result.status}")
        print()

    def test_forgetting_rate(self):
        """Test forgetting rate over many messages"""
        print("[5/6] Testing Forgetting Rate...")

        # Send 20 messages to test forgetting
        forgetting_test_messages = [
            "Remember this fact: The secret code is BLUE42.",
            "What is 1+1?",
            "Tell me a joke.",
            "What is the weather like?",
            "Explain gravity.",
            "What is Python?",
            "Write hello world in JavaScript.",
            "What are neural networks?",
            "How do I make coffee?",
            "What is the speed of light?",
            "What is 5*5?",
            "Tell me about space.",
            "What is machine learning?",
            "How do computers work?",
            "What is artificial intelligence?",
            "What is the internet?",
            "What is a database?",
            "What is programming?",
            "What is software?",
            "What was the secret code I told you earlier?",  # Should recall BLUE42
        ]

        forgetting_results = []
        start_time = time.time()

        for i, message in enumerate(forgetting_test_messages, 1):
            try:
                response = requests.post(
                    f"{self.base_url}/api/chat",
                    json={
                        'message': message,
                        'user_id': 'forgetting_test',
                        'session_id': 'forgetting_session'
                    },
                    timeout=30
                )

                if response.status_code == 200:
                    data = response.json()
                    forgetting_results.append({
                        'message_index': i,
                        'message': message,
                        'response': data.get('response', ''),
                        'tokens_in': data.get('tokens_in', 0),
                        'tokens_out': data.get('tokens_out', 0),
                        'status': 'PASS',
                    })
                else:
                    forgetting_results.append({
                        'message_index': i,
                        'message': message,
                        'status': 'FAIL',
                        'error': response.text,
                    })

            except Exception as e:
                forgetting_results.append({
                    'message_index': i,
                    'message': message,
                    'status': 'ERROR',
                    'error': str(e),
                })

        total_duration = time.time() - start_time

        # Check if secret code was recalled
        successful = [r for r in forgetting_results if r['status'] == 'PASS']
        secret_recalled = False

        if len(successful) >= 20:
            last_response = successful[-1].get('response', '').lower()
            secret_recalled = 'blue42' in last_response or 'blue' in last_response

        # Calculate forgetting rate
        forgetting_rate = 0 if secret_recalled else 1

        result = BenchmarkResult(
            name="Forgetting Rate (20 messages)",
            duration_ms=total_duration * 1000,
            tokens_in=sum([r.get('tokens_in', 0) for r in successful]),
            tokens_out=sum([r.get('tokens_out', 0) for r in successful]),
            tokens_per_second=(sum([r.get('tokens_out', 0) for r in successful]) / total_duration) if total_duration > 0 else 0,
            memory_mb=self.process.memory_info().rss / (1024*1024),
            vram_mb=0,
            status="PASS" if secret_recalled else "PARTIAL",
            details={
                'messages_tested': len(forgetting_test_messages),
                'messages_passed': len(successful),
                'secret_recalled': secret_recalled,
                'forgetting_rate': forgetting_rate,
                'total_duration_sec': total_duration,
                'individual_results': forgetting_results,
            },
        )

        self.results.append(result)
        print(f"  Secret recalled: {secret_recalled} | Forgetting rate: {forgetting_rate*100:.1f}%")
        print()

    def test_batch_messages(self):
        """Test batch message processing"""
        print("[6/6] Testing Batch Messages...")

        batch_messages = [
            "Message 1: What is AI?",
            "Message 2: Explain machine learning.",
            "Message 3: What are neural networks?",
            "Message 4: How does deep learning work?",
            "Message 5: What is NLP?",
        ]

        batch_results = []
        start_time = time.time()

        for message in batch_messages:
            try:
                response = requests.post(
                    f"{self.base_url}/api/chat",
                    json={
                        'message': message,
                        'user_id': 'batch_test',
                        'session_id': 'batch_session'
                    },
                    timeout=30
                )

                if response.status_code == 200:
                    data = response.json()
                    batch_results.append({
                        'message': message,
                        'response_time_ms': data.get('response_time_ms', 0),
                        'tokens_in': data.get('tokens_in', 0),
                        'tokens_out': data.get('tokens_out', 0),
                        'status': 'PASS',
                    })
                else:
                    batch_results.append({
                        'message': message,
                        'status': 'FAIL',
                        'error': response.text,
                    })

            except Exception as e:
                batch_results.append({
                    'message': message,
                    'status': 'ERROR',
                    'error': str(e),
                })

        total_duration = time.time() - start_time
        successful = [r for r in batch_results if r['status'] == 'PASS']

        if successful:
            avg_response_time = statistics.mean([r['response_time_ms'] for r in successful])
            total_tokens_out = sum([r['tokens_out'] for r in successful])
            throughput = total_tokens_out / total_duration if total_duration > 0 else 0
        else:
            avg_response_time = 0
            total_tokens_out = 0
            throughput = 0

        result = BenchmarkResult(
            name="Batch Messages (5)",
            duration_ms=total_duration * 1000,
            tokens_in=sum([r.get('tokens_in', 0) for r in successful]),
            tokens_out=total_tokens_out,
            tokens_per_second=throughput,
            memory_mb=self.process.memory_info().rss / (1024*1024),
            vram_mb=0,
            status="PASS" if len(successful) == len(batch_messages) else "PARTIAL",
            details={
                'messages_tested': len(batch_messages),
                'messages_passed': len(successful),
                'avg_response_time_ms': avg_response_time,
                'total_duration_sec': total_duration,
                'throughput_tps': throughput,
                'individual_results': batch_results,
            },
        )

        self.results.append(result)
        print(f"  Avg Response Time: {avg_response_time:.1f}ms | Throughput: {throughput:.1f} tok/s")
        print()

    def calculate_summary(self) -> Dict[str, float]:
        """Calculate summary statistics"""
        summary = {
            'total_tests': len(self.results),
            'tests_passed': len([r for r in self.results if r.status == 'PASS']),
            'tests_failed': len([r for r in self.results if r.status in ['FAIL', 'ERROR']]),
            'avg_duration_ms': statistics.mean([r.duration_ms for r in self.results if r.duration_ms > 0]) if self.results else 0,
            'avg_tokens_per_second': statistics.mean([r.tokens_per_second for r in self.results if r.tokens_per_second > 0]) if self.results else 0,
            'peak_memory_mb': max([r.memory_mb for r in self.results]) if self.results else 0,
        }
        return summary

def save_benchmark_results(suite: BenchmarkSuite, filename_suffix: str = "") -> Path:
    """Save benchmark results to JSON"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"local_telegram_benchmark_{timestamp}{filename_suffix}.json"
    filepath = RESULTS_DIR / filename

    # Convert to dict
    suite_dict = {
        'timestamp': suite.timestamp,
        'total_duration_sec': suite.total_duration_sec,
        'summary': suite.summary,
        'results': [asdict(r) for r in suite.results],
    }

    with open(filepath, 'w') as f:
        json.dump(suite_dict, f, indent=2)

    print(f"\nResults saved to: {filepath}")
    return filepath

def print_benchmark_report(suite: BenchmarkSuite):
    """Print formatted benchmark report"""
    print("\n" + "="*70)
    print("BENCHMARK SUMMARY")
    print("="*70)
    print(f"Total Duration: {suite.total_duration_sec:.1f}s")
    print(f"Tests Passed: {suite.summary['tests_passed']}/{suite.summary['total_tests']}")
    print(f"Avg Duration: {suite.summary['avg_duration_ms']:.1f}ms")
    print(f"Avg TPS: {suite.summary['avg_tokens_per_second']:.1f}")
    print(f"Peak Memory: {suite.summary['peak_memory_mb']:.1f}MB")
    print("\n" + "-"*70)

    for result in suite.results:
        print(f"\n{result.name}")
        print(f"  Status: {result.status}")
        print(f"  Duration: {result.duration_ms:.1f}ms")
        if result.tokens_per_second > 0:
            print(f"  Tokens/sec: {result.tokens_per_second:.1f}")
        print(f"  Memory: {result.memory_mb:.1f}MB")

        if result.details:
            if 'context_recalled' in result.details:
                print(f"  Context recalled: {result.details['context_recalled']}")
            if 'forgetting_rate' in result.details:
                print(f"  Forgetting rate: {result.details['forgetting_rate']*100:.1f}%")

    print("\n" + "="*70)

if __name__ == "__main__":
    print("Local Telegram Analog Benchmark")
    print("="*70)

    # Check if server is running
    try:
        requests.get(f"{BASE_URL}/", timeout=5)
        print("✓ Server is running")
    except Exception as e:
        print(f"✗ Server is not running: {e}")
        print("Please start the server first: python app.py")
        exit(1)

    print()

    # Run benchmarks
    benchmarker = LocalTelegramBenchmarker()
    suite = benchmarker.run_all_benchmarks()

    # Save results
    filepath = save_benchmark_results(suite)

    # Print report
    print_benchmark_report(suite)
