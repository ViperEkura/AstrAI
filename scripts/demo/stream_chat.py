"""Minimal streaming chat CLI with thinking, budget, and tool calling."""

import asyncio
import json
import logging
import subprocess
import time
from argparse import ArgumentParser, BooleanOptionalAction
from collections.abc import Callable
from contextlib import aclosing
from pathlib import Path
from typing import Any, Dict, List, Tuple

try:
    import readline  # noqa: F401
except ImportError:
    pass

from astrai.inference import EngineConfig, InferenceEngine, SamplingParams
from astrai.inference.parsers import ParsedDelta, ParserManager
from astrai.tokenize.tokenizer import StreamDecoder

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DIM, RESET = "\033[90m", "\033[0m"
ApproveFn = Callable[[str, dict[str, Any]], bool]


def _spec(name: str, desc: str, props: dict[str, str], req: list[str]):
    p = {k: {"type": v} for k, v in props.items()}
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": desc,
            "parameters": {"type": "object", "properties": p, "required": req},
        },
    }


DEMO_TOOLS = [
    _spec(
        "read_file",
        "Read lines from a text file.",
        {"path": "string", "start_line": "integer", "end_line": "integer"},
        ["path"],
    ),
    _spec(
        "write_file",
        "Create or overwrite a text file.",
        {"path": "string", "content": "string"},
        ["path", "content"],
    ),
    _spec(
        "run_command",
        "Run a shell command and return exit code, stdout, stderr.",
        {"command": "string"},
        ["command"],
    ),
]


def execute_tool(name: str, a: dict[str, Any], *, approve: ApproveFn | None = None):
    if name in ("write_file", "run_command") and approve and not approve(name, a):
        return {"error": "Rejected by user"}
    if name == "read_file":
        p = Path(str(a.get("path", ""))).expanduser()
        if not p.is_file():
            return {"error": f"File not found: {p}"}
        s = max(1, int(a.get("start_line") or 1))
        e = min(s + 199, max(s, int(a.get("end_line") or 120)))
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        body = "\n".join(lines[s - 1 : e])[:8000]
        return {
            "path": str(p.resolve()),
            "range": f"{s}-{min(e, len(lines))}",
            "content": body,
        }
    if name == "write_file":
        p = Path(str(a.get("path", ""))).expanduser()
        text = str(a.get("content", ""))
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
        return {"path": str(p.resolve()), "bytes": len(text.encode("utf-8"))}
    if name == "run_command":
        cmd = str(a.get("command", "")).strip()
        if not cmd:
            return {"error": "Empty command"}
        try:
            r = subprocess.run(
                ["bash", "-c", cmd],
                check=False,
                capture_output=True,
                text=True,
                timeout=30,
            )
            return {
                "returncode": r.returncode,
                "stdout": r.stdout[:6000],
                "stderr": r.stderr[:2000],
            }
        except (OSError, subprocess.TimeoutExpired) as exc:
            return {"error": str(exc)}
    return {"error": f"Unknown tool: {name}"}


def split_output(
    raw: str,
    think_on: bool,
    *,
    starts_in_thinking: bool = False,
    tools_on: bool = True,
    tokenizer: Any = None,
) -> Tuple[str, str, List[Dict[str, Any]]]:
    tool_parser_name = "json" if tools_on else None
    parser = ParserManager.create_pipeline(
        tokenizer,
        reasoning_parser="think",
        tool_call_parser=tool_parser_name,
        starts_in_thinking=starts_in_thinking,
    )
    parsed = parser.parse_complete(raw)
    rc, content = parsed.reasoning, parsed.content
    if not rc and think_on and "</think>" in raw:
        parser_prefilled = ParserManager.create_pipeline(
            tokenizer,
            reasoning_parser="think",
            tool_call_parser=tool_parser_name,
            starts_in_thinking=True,
        )
        parsed = parser_prefilled.parse_complete(raw)
        rc, content = parsed.reasoning, parsed.content
    calls: List[Dict[str, Any]] = []
    for tc in parsed.tool_calls:
        try:
            parsed_args = json.loads(tc.arguments) if tc.arguments else {}
        except ValueError:
            parsed_args = {}
        calls.append(
            {
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.name, "arguments": parsed_args},
            }
        )
    return rc, content.strip(), calls


class TerminalUI:
    def __init__(self) -> None:
        self.has_block = self.started = False
        self.th_nl = 0

    def _sep(self) -> None:
        if self.has_block:
            print(flush=True)
        self.has_block = True

    def __call__(self, ev: str, *a: Any) -> None:
        if ev == "turn":
            self.has_block = False
        elif ev == "step":
            self.started, self.th_nl = False, 0
            if a[0]:
                self._sep()
                print(f"{DIM}- thinking", flush=True)
        elif ev == "think":
            p = a[0]
            if not self.started:
                if not p.strip():
                    return
                self.started, p = True, p.lstrip("\n")
            s = p.rstrip("\n")
            if s:
                if self.th_nl:
                    print("\n" * self.th_nl, end="", flush=True)
                    self.th_nl = 0
                print(s, end="", flush=True)
            self.th_nl += len(p) - len(s)
        elif ev == "text":
            p = a[0]
            if not self.started:
                if not p.strip():
                    return
                self.started = True
                self._sep()
                p = p.lstrip("\n")
            print(p, end="", flush=True)
        elif ev == "think_end":
            print(RESET, flush=True)
            self.started, self.th_nl = False, 0
        elif ev == "step_end" and (a[0] or self.started):
            print(RESET if a[0] else "", flush=True)
        elif ev == "tool_call":
            self._sep()
            args_s = json.dumps(a[1], ensure_ascii=False)
            print(f"{DIM}- tool · {a[0]}({args_s}){RESET}", flush=True)
        elif ev == "tool_result":
            s = json.dumps(a[0], ensure_ascii=False)
            print(f"{DIM}  {s[:160] + '...' if len(s) > 160 else s}{RESET}", flush=True)
        elif ev == "stats":
            pt, ng, ttft, tps, note = a
            ex = f"  {DIM}({note}){RESET}" if note else ""
            print(
                f"{DIM}{pt}+{ng} tok · ttft {ttft:.0f}ms · {tps:.1f} tok/s{RESET}{ex}\n",
                flush=True,
            )
        elif ev == "full":
            print(f"{DIM}Context full ({a[0]}/{a[1]}). /clear{RESET}\n")


def stream_tokens(
    engine: InferenceEngine,
    prompt: str,
    on_token,
    *,
    sampling: SamplingParams,
    max_tokens: int,
    ensure_token_closure: bool = False,
    thinking_budget: int | None = None,
) -> tuple[int, float, float]:
    async def _drive() -> tuple[int, float, float]:
        n, t0, t1 = 0, time.perf_counter(), None
        async with aclosing(
            engine.stream(
                prompt,
                sampling=sampling,
                max_tokens=max_tokens,
                ensure_token_closure=ensure_token_closure,
                thinking_budget=thinking_budget,
            )
        ) as st:
            async for ch in st:
                for tid in ch.delta_token_ids:
                    if t1 is None:
                        t1 = time.perf_counter()
                    n += 1
                    on_token(tid)
        t2 = time.perf_counter()
        if t1 is None:
            return 0, 0.0, 0.0
        ttft_ms = (t1 - t0) * 1000.0
        tps = (n - 1) / max(t2 - t1, 1e-6) if n > 1 else n / max(t2 - t0, 1e-6)
        return n, ttft_ms, tps

    return asyncio.run(_drive())


def run_turn(
    engine, tok, smap, st, query: str, args, sampling: SamplingParams, on_event, on_tool
):
    st["msgs"].append({"role": "user", "content": query})
    on_event("turn")
    for step in range(args.max_tool_steps + 1):
        prompt = tok.apply_chat_template(
            st["msgs"],
            tools=st["tools"] if st["tools_on"] else None,
            enable_thinking=st["think_on"],
            tokenize=False,
            add_generation_prompt=True,
        )
        ptoks = len(tok.encode(prompt, add_special_tokens=False))
        rem = args.max_seq_len - ptoks
        if rem <= 16:
            on_event("full", ptoks, args.max_seq_len)
            break
        dec, pieces = StreamDecoder(tok), []
        output_parser = ParserManager.create_pipeline(
            tok,
            reasoning_parser="think",
            tool_call_parser="json" if st["tools_on"] else None,
            prompt=prompt,
        )
        starts_think = output_parser.in_reasoning
        in_think_ui = starts_think
        on_event("step", starts_think)

        def _dispatch(delta: ParsedDelta) -> None:
            nonlocal in_think_ui
            if delta.reasoning:
                if not in_think_ui:
                    on_event("step", True)
                    in_think_ui = True
                on_event("think", delta.reasoning)
            if delta.content or delta.tool_calls:
                if in_think_ui:
                    on_event("think_end")
                    in_think_ui = False
                if delta.content:
                    on_event("text", delta.content)

        def on_token(tid: int, _d=dec, _p=pieces) -> None:
            piece = smap[tid] if tid in smap else _d.push(tid)
            _p.append(piece)
            for ev in output_parser.feed(piece, delta_token_ids=[tid]):
                _dispatch(ev)

        n_gen, ttft_ms, tps = stream_tokens(
            engine,
            prompt,
            on_token,
            sampling=sampling,
            max_tokens=min(args.max_tokens, rem),
            ensure_token_closure=True,
            thinking_budget=st["budget"] if st["think_on"] else None,
        )
        for ev in output_parser.finalize():
            _dispatch(ev)
        on_event("step_end", in_think_ui)
        rc, content, calls = split_output(
            "".join(pieces),
            st["think_on"],
            starts_in_thinking=starts_think,
            tools_on=st["tools_on"],
            tokenizer=tok,
        )
        msg: dict[str, Any] = {"role": "assistant", "content": content}
        if rc:
            msg["reasoning_content"] = rc
        if calls:
            msg["tool_calls"] = calls
        st["msgs"].append(msg)
        if not calls or not st["tools_on"] or step >= args.max_tool_steps:
            note = (
                f"max_tool_steps={args.max_tool_steps}"
                if calls and st["tools_on"]
                else ""
            )
            on_event("stats", ptoks, n_gen, ttft_ms, tps, note)
            break
        for tc in calls:
            fn, fa = tc["function"]["name"], tc["function"]["arguments"]
            on_event("tool_call", fn, fa)
            res = on_tool(fn, fa)
            on_event("tool_result", res)
            st["msgs"].append(
                {"role": "tool", "tool_call_id": tc["id"], "content": res}
            )


def parse_args():
    p = ArgumentParser(description="Minimal streaming chat CLI")
    p.add_argument("--prompt", help="Generate once; omit for interactive input")
    p.add_argument("--model_path", type=Path, default=PROJECT_ROOT / "model")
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


def run_chat(args) -> None:
    logging.getLogger("astrai").setLevel(logging.WARNING)
    page_size = 16
    kv_tokens = ((args.max_seq_len + page_size - 1) // page_size) * page_size
    engine = InferenceEngine.from_path(
        args.model_path,
        config=EngineConfig(
            max_batch_size=1,
            max_seq_len=args.max_seq_len,
            page_size=page_size,
            kv_tokens=kv_tokens,
        ),
    )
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
    sys_msgs = (
        [{"role": "system", "content": args.system_prompt}]
        if args.system_prompt
        else []
    )
    st = {
        "msgs": list(sys_msgs),
        "tools": tools,
        "think_on": args.enable_thinking,
        "tools_on": bool(tools),
        "budget": args.thinking_budget or None,
    }
    chat_sampling = SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        frequency_penalty=args.frequency_penalty,
        rep_window=args.rep_window,
    )
    raw_sampling = SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
    )
    ui = TerminalUI()
    approve = (
        None
        if args.auto_approve
        else (lambda _n, _a: input("  allow? [y/N]: ").strip().lower() in ("y", "yes"))
    )

    def status_parts() -> str:
        parts = [
            f"ctx={args.max_seq_len}",
            f"think={'on' if st['think_on'] else 'off'}",
            f"tools={'on' if st['tools_on'] else 'off'}",
        ]
        if st["budget"]:
            parts.append(f"budget={st['budget']}")
        return ", ".join(parts)

    if args.prompt is None and not args.raw:
        print(
            f"AstrAI  ({status_parts()})\n"
            f"{DIM}  /think   toggle thinking mode\n"
            f"  /tools   toggle demo tools\n"
            f"  /clear   clear conversation\n"
            f"  /quit    exit{RESET}\n"
        )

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
                    st["msgs"] = list(sys_msgs)
                elif cmd == "/think":
                    st["think_on"] = (
                        (not st["think_on"])
                        if not val
                        else val in ("on", "true", "1", "yes")
                    )
                elif cmd == "/tools":
                    st["tools_on"] = (
                        (not st["tools_on"])
                        if not val
                        else val in ("on", "true", "1", "yes")
                    )
                    if st["tools_on"] and not st["tools"]:
                        st["tools"] = list(DEMO_TOOLS)
                print(f"{DIM}({status_parts()}, msgs={len(st['msgs'])}){RESET}\n")
                continue
            prev_len = len(st["msgs"])
            try:
                if args.raw:
                    print(query, end="", flush=True)
                    dec = StreamDecoder(tok)

                    def raw_cb(tid: int, d=dec) -> None:
                        print(d.push(tid), end="", flush=True)

                    stream_tokens(
                        engine,
                        query,
                        raw_cb,
                        sampling=raw_sampling,
                        max_tokens=args.max_tokens,
                    )
                    print()
                else:

                    def on_tool(n: str, a: dict[str, Any]):
                        return execute_tool(n, a, approve=approve)

                    run_turn(
                        engine, tok, smap, st, query, args, chat_sampling, ui, on_tool
                    )
            except KeyboardInterrupt:
                st["msgs"] = st["msgs"][:prev_len]
                print(f"{RESET}\n{DIM}(interrupted){RESET}\n", flush=True)
                if args.prompt is not None:
                    break
            if args.prompt is not None:
                break
    finally:
        engine.shutdown()


def chat():
    try:
        run_chat(parse_args())
    except KeyboardInterrupt:
        print()


if __name__ == "__main__":
    chat()
