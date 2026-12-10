"""Minimal streaming chat CLI with thinking, budget, and tool calling."""

import asyncio
import json
import logging
import re
import subprocess
import time
from argparse import ArgumentParser, BooleanOptionalAction
from contextlib import aclosing
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    import readline  # noqa: F401
except ImportError:
    pass

from astrai import build_engine
from astrai.tokenize.tokenizer import StreamDecoder

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TOOL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
DIM, RESET = "\033[90m", "\033[0m"


def _tool(name: str, desc: str, props: Dict[str, Any], req: List[str]):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": desc,
            "parameters": {"type": "object", "properties": props, "required": req},
        },
    }


DEMO_TOOLS = [
    _tool("list_dir", "List files in a directory.", {"path": {"type": "string"}}, []),
    _tool(
        "read_file",
        "Read lines from a text file.",
        {
            "path": {"type": "string"},
            "start_line": {"type": "integer"},
            "end_line": {"type": "integer"},
        },
        ["path"],
    ),
    _tool(
        "write_file",
        "Create or overwrite a text file.",
        {"path": {"type": "string"}, "content": {"type": "string"}},
        ["path", "content"],
    ),
    _tool(
        "run_command",
        "Run a shell command and return exit code, stdout, stderr.",
        {"command": {"type": "string"}},
        ["command"],
    ),
]


def run_tool(name: str, args: Dict[str, Any], *, auto_approve: bool = False):
    if name == "list_dir":
        p = Path(str(args.get("path") or ".")).expanduser()
        if not p.is_dir():
            return {"error": f"Not a directory: {p}"}
        entries = [
            f"{x.name}/" if x.is_dir() else x.name for x in sorted(p.iterdir())[:80]
        ]
        return {"path": str(p.resolve()), "entries": entries}
    if name == "read_file":
        p = Path(str(args.get("path", ""))).expanduser()
        if p.is_dir():
            return {
                "error": f"Path is a directory, not a file: {p}. Use list_dir instead."
            }
        if not p.is_file():
            return {"error": f"File not found: {p}"}
        s = max(1, int(args.get("start_line") or 1))
        e = min(s + 199, max(s, int(args.get("end_line") or 120)))
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        return {
            "path": str(p.resolve()),
            "range": f"{s}-{min(e, len(lines))}",
            "content": "\n".join(lines[s - 1 : e])[:8000],
        }
    if name in ("write_file", "run_command") and not auto_approve:
        ans = input("  allow? [y/N]: ").strip().lower()
        if ans not in ("y", "yes"):
            return {"error": "Rejected by user"}
    if name == "write_file":
        p = Path(str(args.get("path", ""))).expanduser()
        text = str(args.get("content", ""))
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
        return {"path": str(p.resolve()), "bytes": len(text.encode("utf-8"))}
    if name == "run_command":
        cmd = str(args.get("command", "")).strip()
        if not cmd:
            return {"error": "Empty command"}
        try:
            r = subprocess.run(
                cmd, shell=True, capture_output=True, text=True, timeout=30
            )
            return {
                "returncode": r.returncode,
                "stdout": r.stdout[:6000],
                "stderr": r.stderr[:2000],
            }
        except subprocess.TimeoutExpired:
            return {"error": "Timed out after 30s"}
    return {"error": f"Unknown tool: {name}"}


def split_output(raw: str, think_on: bool) -> Tuple[str, str, List[Dict[str, Any]]]:
    rc, rest = "", raw
    if think_on and "</think>" in raw:
        rc, rest = raw.split("</think>", 1)
        rc, rest = rc.strip(), rest.lstrip("\n")
    calls = []
    for i, m in enumerate(TOOL_RE.finditer(rest), 1):
        try:
            obj = json.loads(m.group(1))
            a = obj.get("arguments", {})
            if isinstance(a, str):
                a = json.loads(a)
            if isinstance(obj, dict) and obj.get("name"):
                calls.append(
                    {
                        "id": f"call_{i}",
                        "type": "function",
                        "function": {"name": obj["name"], "arguments": a},
                    }
                )
        except Exception:
            pass
    return rc, TOOL_RE.sub("", rest).strip(), calls


def parse_args():
    p = ArgumentParser(description="Minimal streaming chat CLI")
    p.add_argument("--prompt", help="Generate once; omit for interactive input")
    p.add_argument("--model_path", type=Path, default=PROJECT_ROOT / "params")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top_p", type=float, default=0.95)
    p.add_argument("--top_k", type=int, default=50)
    p.add_argument("--max_seq_len", type=int, default=16384)
    p.add_argument("--max_tokens", type=int, default=2048)
    p.add_argument("--frequency_penalty", type=float, default=0.0)
    p.add_argument("--rep_window", type=int, default=64)
    p.add_argument("--system_prompt", type=str, default="")
    p.add_argument("--raw", action="store_true")
    p.add_argument("--enable-thinking", action=BooleanOptionalAction, default=False)
    p.add_argument("--thinking-budget", type=int, default=0)
    p.add_argument(
        "--enforce-thinking-closure", action=BooleanOptionalAction, default=True
    )
    p.add_argument("--tools", type=Path, default=None)
    p.add_argument("--demo-tools", action="store_true")
    p.add_argument("--auto-approve", action="store_true")
    p.add_argument("--max-tool-steps", type=int, default=5)
    args = p.parse_args()
    if args.raw and (
        args.enable_thinking or args.tools or args.demo_tools or args.system_prompt
    ):
        p.error("--raw cannot be combined with chat options")
    return args


async def run_chat(args):
    logging.getLogger("astrai").setLevel(logging.WARNING)
    engine = build_engine(args.model_path, max_seq_len=args.max_seq_len)
    tok = engine.tokenizer
    smap = {}
    for tag in ("<think>", "</think>", "<tool_call>", "</tool_call>"):
        ids = tok.encode(tag, add_special_tokens=False)
        ids = ids[0] if ids and isinstance(ids[0], list) else ids
        if len(ids) == 1:
            smap[int(ids[0])] = tag

    tools = (
        json.loads(args.tools.read_text(encoding="utf-8"))
        if args.tools
        else (list(DEMO_TOOLS) if args.demo_tools else [])
    )
    think_on, tools_on = args.enable_thinking, bool(tools)
    budget: Optional[int] = args.thinking_budget or None
    msgs: List[Dict[str, Any]] = (
        [{"role": "system", "content": args.system_prompt}]
        if args.system_prompt
        else []
    )

    def show_status():
        b = budget or "unlimited"
        print(
            f"{DIM}think={'on' if think_on else 'off'}  "
            f"tools={'on' if tools_on else 'off'}  "
            f"budget={b}  msgs={len(msgs)}{RESET}\n"
        )

    if args.prompt is None and not args.raw:
        print(
            f"AstrAI · {args.model_path.name} · {args.max_seq_len} ctx\n"
            f"{DIM}/think on|off · /tools on|off · /budget <N|0> · /clear · /quit{RESET}"
        )
        show_status()

    try:
        while True:
            try:
                query = args.prompt if args.prompt is not None else input(">> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not query:
                if args.prompt is not None:
                    break
                continue

            if not args.raw and args.prompt is None and query.startswith("/"):
                cmd, _, val = query.partition(" ")
                cmd, val = cmd.lower(), val.strip().lower()
                if cmd in ("/quit", "/exit"):
                    break
                if cmd == "/clear":
                    msgs = (
                        [{"role": "system", "content": args.system_prompt}]
                        if args.system_prompt
                        else []
                    )
                elif cmd == "/think":
                    think_on = val in ("on", "true", "1", "yes")
                elif cmd == "/tools":
                    tools_on = val in ("on", "true", "1", "yes")
                    if tools_on and not tools:
                        tools = list(DEMO_TOOLS)
                elif cmd == "/budget":
                    budget = int(val) if val.isdigit() and int(val) > 0 else None
                show_status()
                continue

            if args.raw:
                print(query, end="", flush=True)
                dec = StreamDecoder(tok)
                async with aclosing(
                    engine.generate_events(
                        query,
                        max_tokens=args.max_tokens,
                        temperature=args.temperature,
                        top_p=args.top_p,
                        top_k=args.top_k,
                        do_sample=args.temperature > 0,
                    )
                ) as st:
                    async for ch in st:
                        for tid in ch.delta_token_ids:
                            print(dec.push(tid), end="", flush=True)
                print()
                if args.prompt is not None:
                    break
                continue

            msgs.append({"role": "user", "content": query})
            has_block = False
            for step in range(args.max_tool_steps + 1):
                prompt = tok.apply_chat_template(
                    msgs,
                    tools=tools if tools_on else None,
                    enable_thinking=think_on,
                    tokenize=False,
                    add_generation_prompt=True,
                )
                ptoks = len(tok.encode(prompt, add_special_tokens=False))
                rem = args.max_seq_len - ptoks
                if rem <= 16:
                    print(
                        f"{DIM}Context full ({ptoks}/{args.max_seq_len}). /clear{RESET}\n"
                    )
                    break

                extra: Dict[str, Any] = {}
                if hasattr(engine, "build_block_cap"):
                    if think_on and args.enforce_thinking_closure:
                        extra["enforce_thinking_closure"] = True
                        if budget is not None:
                            extra["thinking_budget"] = budget
                    if tools_on:
                        extra["enforce_tool_call_closure"] = True

                dec, pieces = StreamDecoder(tok), []
                in_th, saw_th, th_nl, saw_answer = think_on, False, 0, False
                in_tc, n_gen, t0 = False, 0, time.perf_counter()
                if in_th:
                    if has_block:
                        print(flush=True)
                    print(f"{DIM}- thinking", flush=True)
                    has_block = True

                async with aclosing(
                    engine.generate_events(
                        prompt,
                        max_tokens=min(args.max_tokens, rem),
                        temperature=args.temperature,
                        top_p=args.top_p,
                        top_k=args.top_k,
                        do_sample=args.temperature > 0,
                        frequency_penalty=args.frequency_penalty,
                        rep_window=args.rep_window,
                        **extra,
                    )
                ) as st:
                    async for ch in st:
                        for tid in ch.delta_token_ids:
                            n_gen += 1
                            piece = smap[tid] if tid in smap else dec.push(tid)
                            pieces.append(piece)
                            if in_th:
                                if piece == "</think>":
                                    print(f"{RESET}", flush=True)
                                    in_th = False
                                else:
                                    if not saw_th:
                                        if not piece.strip():
                                            continue
                                        saw_th = True
                                        piece = piece.lstrip("\n")
                                    stripped = piece.rstrip("\n")
                                    tail = len(piece) - len(stripped)
                                    if stripped:
                                        if th_nl:
                                            print("\n" * th_nl, end="", flush=True)
                                            th_nl = 0
                                        print(stripped, end="", flush=True)
                                    th_nl += tail
                            elif piece == "<tool_call>":
                                in_tc = True
                            elif piece == "</tool_call>":
                                in_tc = False
                            elif not in_tc:
                                if not saw_answer:
                                    if not piece.strip():
                                        continue
                                    saw_answer = True
                                    if has_block:
                                        print(flush=True)
                                    has_block = True
                                    print(piece.lstrip("\n"), end="", flush=True)
                                else:
                                    print(piece, end="", flush=True)

                if in_th:
                    print(f"{RESET}", flush=True)
                elif saw_answer:
                    print(flush=True)
                dt = max(time.perf_counter() - t0, 1e-6)
                stats_line = f"{DIM}{ptoks}+{n_gen} tok · {n_gen / dt:.1f} tok/s{RESET}"

                rc, content, calls = split_output("".join(pieces), think_on)
                msg: Dict[str, Any] = {"role": "assistant", "content": content}
                if rc:
                    msg["reasoning_content"] = rc
                if calls:
                    msg["tool_calls"] = calls
                msgs.append(msg)

                if not calls or not tools_on:
                    print(f"{stats_line}\n", flush=True)
                    break
                if step >= args.max_tool_steps:
                    print(
                        f"{stats_line}  {DIM}(max_tool_steps={args.max_tool_steps}){RESET}\n",
                        flush=True,
                    )
                    break
                for tc in calls:
                    fn, fa = tc["function"]["name"], tc["function"]["arguments"]
                    if has_block:
                        print(flush=True)
                    has_block = True
                    print(
                        f"{DIM}- tool · {fn}({json.dumps(fa, ensure_ascii=False)}){RESET}",
                        flush=True,
                    )
                    res = run_tool(fn, fa, auto_approve=args.auto_approve)
                    summary = json.dumps(res, ensure_ascii=False)
                    if len(summary) > 160:
                        summary = summary[:160] + "..."
                    print(f"{DIM}  {summary}{RESET}", flush=True)
                    msgs.append(
                        {"role": "tool", "tool_call_id": tc["id"], "content": res}
                    )
            if args.prompt is not None:
                break
    finally:
        engine.shutdown()


def chat():
    asyncio.run(run_chat(parse_args()))


if __name__ == "__main__":
    chat()
