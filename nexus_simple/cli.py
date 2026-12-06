"""Zero-dependency CLI for NexusMemory (ingest, ask, chat, plan, goal, ask-context, forget, compact, stats)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .memory import NexusMemory
from .runtimes.local_llm import ConsoleThinkingObserver


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="nexus-simple", description="NexusMemory CLI")
    parser.add_argument("--save-dir", default=None, help="Directory for persistent SQLite stores")
    parser.add_argument("--namespace", default="default", help="Memory namespace")
    parser.add_argument("--embed-provider", default="hash_offline", help="Embedding provider")
    parser.add_argument("--no-bpcn", action="store_true", help="Disable BPCN budget controller")
    parser.add_argument("--local-backend", default="lmstudio", help="Local LLM backend preset")
    parser.add_argument("--llm-model", default="local-model", help="Local LLM model identifier")
    parser.add_argument("--llm-url", default=None, help="Explicit OpenAI-compatible chat endpoint URL")

    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="Ingest text or file into memory")
    group = p_ingest.add_mutually_exclusive_group(required=True)
    group.add_argument("--text", help="Text to ingest")
    group.add_argument("--file", help="Path to UTF-8 text file to ingest")

    p_ctx = sub.add_parser("ask-context", help="Retrieve memory context for a question")
    p_ctx.add_argument("question", help="Question or query")
    p_ctx.add_argument("--top-k", type=int, default=None, help="Override top_k")

    for cmd in ("ask", "chat"):
        p_llm = sub.add_parser(cmd, help=f"Run {cmd} with configurable reasoning mode and optional live stream")
        p_llm.add_argument("prompt", help="User question or message")
        p_llm.add_argument("--reasoning-mode", choices=("fast", "thinking", "extended", "auto"), default="fast")
        p_llm.add_argument("--stream", action="store_true", help="Stream live context, thoughts, and tokens")
        p_llm.add_argument("--hide-thinking", action="store_true", help="Suppress [THINK] output when streaming")
        p_llm.add_argument("--json-mode", action="store_true", help="Request JSON object response format")

    p_plan = sub.add_parser("plan", help="Plan Mode: decompose a task and optionally execute step-by-step")
    p_plan.add_argument("prompt", help="Task or goal to plan")
    p_plan.add_argument("--execute", action="store_true", help="Execute planned steps sequentially")
    p_plan.add_argument("--max-steps", type=int, default=5, help="Maximum steps in plan")
    p_plan.add_argument("--tools", action="store_true", help="Enable built-in safe memory & math tools")
    p_plan.add_argument("--reasoning-mode", choices=("fast", "thinking", "extended", "auto"), default="thinking")
    p_plan.add_argument("--stream", action="store_true", help="Stream live plan/step/think output")
    p_plan.add_argument("--hide-thinking", action="store_true")

    p_goal = sub.add_parser("goal", help="Goal Mode: iterate plan -> execute -> verify until goal criteria pass")
    p_goal.add_argument("prompt", help="Target goal to achieve")
    p_goal.add_argument("--criteria", action="append", default=[], help="Success criterion (repeatable)")
    p_goal.add_argument("--max-iterations", type=int, default=4, help="Max goal verification rounds")
    p_goal.add_argument("--tools", action="store_true", help="Enable built-in safe memory & math tools")
    p_goal.add_argument("--reasoning-mode", choices=("fast", "thinking", "extended", "auto"), default="thinking")
    p_goal.add_argument("--stream", action="store_true", help="Stream live goal iterations & verification")
    p_goal.add_argument("--hide-thinking", action="store_true")

    p_dep = sub.add_parser("deploy", help="Deploy Mode: build, deploy, run tests, and build a bug list")
    p_dep.add_argument("target_dir", nargs="?", default=".", help="Project directory to build and test")
    p_dep.add_argument("--build-cmd", default=None, help="Explicit build command")
    p_dep.add_argument("--deploy-cmd", default=None, help="Explicit deploy/smoke command")
    p_dep.add_argument("--test-cmd", default=None, help="Explicit test command")
    p_dep.add_argument("--dry-run", action="store_true", help="Inspect build/deploy/test plan without executing")
    p_dep.add_argument("--no-llm", action="store_true", help="Skip LLM root-cause diagnosis on failures")
    p_dep.add_argument("--reasoning-mode", choices=("fast", "thinking", "extended", "auto"), default="fast")
    p_dep.add_argument("--stream", action="store_true", help="Stream deploy stages, bugs, and diagnosis")

    for cfg_cmd in ("configurate", "configure"):
        p_cfg = sub.add_parser(cfg_cmd, help="Configurate Mode: audit & install complex dependencies and programs")
        p_cfg.add_argument("target_dir", nargs="?", default=".", help="Project or environment path")
        p_cfg.add_argument("--pkg", action="append", default=[], help="Extra package requirement (repeatable)")
        p_cfg.add_argument("--require-cuda", action="store_true", help="Require CUDA-enabled PyTorch")
        p_cfg.add_argument("--include-optional", action="store_true", help="Include optional-dependencies")
        p_cfg.add_argument("--apply", action="store_true", help="Execute installs and environment updates")
        p_cfg.add_argument("--index-url", default=None, help="Custom pip --index-url (e.g. CUDA wheel index)")
        p_cfg.add_argument("--advisor", action="store_true", help="Use LLM advisor for unresolved dependencies")
        p_cfg.add_argument("--stream", action="store_true", help="Stream audit and setup steps")

    for media_cmd, help_txt in (
        ("image-generator", "Generate image (white canvas -> contour dataset -> PNG)"),
        ("video-generator", "Generate procedural video (white canvas -> contour keyframes -> APNG/AVI)"),
        ("sound-generator", "Generate procedural sound/SFX (silence -> acoustic contour dataset -> WAV)"),
        ("audio-generator", "Alias for sound-generator"),
    ):
        p_med = sub.add_parser(media_cmd, help=help_txt)
        p_med.add_argument("--prompt", default="", help="Natural language description for LLM pixel/physics planning")
        p_med.add_argument("--spec-json", default=None, help="Explicit JSON blueprint or path to spec JSON file")
        p_med.add_argument("--output-dir", default=None, help="Output directory for generated media and contours")
        p_med.add_argument("--stem", default=None, help="Base filename stem")
        p_med.add_argument("--reasoning-mode", choices=("fast", "thinking", "extended", "auto"), default="fast")
        p_med.add_argument("--stream", action="store_true", help="Stream planning, contour, and render stages")

    p_forget = sub.add_parser("forget", help="Forget an entity across all stores")
    p_forget.add_argument("entity", help="Entity name to forget")

    sub.add_parser("compact", help="Physically purge tombstoned vector/evidence entries")
    sub.add_parser("stats", help="Print memory statistics as JSON")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    with NexusMemory(
        save_dir=args.save_dir,
        namespace=args.namespace,
        embed_provider=args.embed_provider,
        use_bpcn=not args.no_bpcn,
        local_backend=args.local_backend,
        llm_model=args.llm_model,
        llm_url=args.llm_url,
    ) as mem:
        if args.command == "ingest":
            text = args.text if args.text is not None else Path(args.file).read_text(encoding="utf-8")
            payload = {"status": mem.ingest(text), "stats": mem.stats()}
        elif args.command == "ask-context":
            ctx = mem.ask_context(args.question, top_k=args.top_k)
            payload = {
                "mode": ctx.mode,
                "retrieved_value": ctx.retrieved_value,
                "revision": ctx.revision,
                "prompt_context": ctx.prompt_context,
            }
        elif args.command in ("ask", "chat"):
            observer = ConsoleThinkingObserver(show_thinking=not args.hide_thinking) if args.stream else None
            fn = mem.ask if args.command == "ask" else mem.chat
            payload = fn(
                args.prompt,
                reasoning_mode=args.reasoning_mode,
                stream=args.stream,
                json_mode=args.json_mode,
                on_event=observer,
            )
            if args.stream:
                return 0
        elif args.command == "plan":
            observer = ConsoleThinkingObserver(show_thinking=not args.hide_thinking) if args.stream else None
            payload = mem.plan(
                args.prompt,
                execute=args.execute,
                max_steps=args.max_steps,
                tools=args.tools,
                reasoning_mode=args.reasoning_mode,
                stream=args.stream,
                on_event=observer,
            )
            if args.stream:
                return 0
        elif args.command == "goal":
            observer = ConsoleThinkingObserver(show_thinking=not args.hide_thinking) if args.stream else None
            payload = mem.run_goal(
                args.prompt,
                success_criteria=args.criteria or None,
                max_iterations=args.max_iterations,
                tools=args.tools,
                reasoning_mode=args.reasoning_mode,
                stream=args.stream,
                on_event=observer,
            )
            if args.stream:
                return 0
        elif args.command == "deploy":
            observer = ConsoleThinkingObserver() if args.stream else None
            payload = mem.deploy(
                args.target_dir,
                build_cmd=args.build_cmd,
                deploy_cmd=args.deploy_cmd,
                test_cmd=args.test_cmd,
                dry_run=args.dry_run,
                use_llm_diagnosis=not args.no_llm,
                reasoning_mode=args.reasoning_mode,
                stream=args.stream,
                on_event=observer,
            )
            if args.stream:
                return 0
        elif args.command in ("configurate", "configure"):
            observer = ConsoleThinkingObserver() if args.stream else None
            payload = mem.configurate(
                args.target_dir,
                packages=args.pkg,
                include_optional=args.include_optional,
                require_cuda=args.require_cuda,
                apply=args.apply,
                pip_index_url=args.index_url,
                use_llm_advisor=args.advisor,
                stream=args.stream,
                on_event=observer,
            )
            if args.stream:
                return 0
        elif args.command in ("image-generator", "video-generator", "sound-generator", "audio-generator"):
            observer = ConsoleThinkingObserver() if args.stream else None
            spec_obj = None
            if args.spec_json:
                sp = Path(args.spec_json)
                raw_spec = sp.read_text(encoding="utf-8") if sp.is_file() else args.spec_json
                spec_obj = json.loads(raw_spec)
            fn_map = {
                "image-generator": mem.generate_image,
                "video-generator": mem.generate_video,
                "sound-generator": mem.generate_sound,
                "audio-generator": mem.generate_sound,
            }
            payload = fn_map[args.command](
                args.prompt,
                spec=spec_obj,
                output_dir=args.output_dir,
                stem=args.stem,
                reasoning_mode=args.reasoning_mode,
                stream=args.stream,
                on_event=observer,
            )
            if args.stream:
                return 0
        elif args.command == "forget":
            payload = {"entity": args.entity, "deleted_facts": mem.forget_entity(args.entity), "stats": mem.stats()}
        elif args.command == "compact":
            payload = mem.compact()
        elif args.command == "stats":
            payload = mem.stats()
        else:
            return 2
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
