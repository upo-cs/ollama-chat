import argparse
import os
import re
import sys
from dataclasses import dataclass
from time import perf_counter
from typing import Any, Optional

from agno.agent import Agent, RunOutput
from agno.models.ollama import Ollama
from agno.models.response import ModelResponse
from agno.run.agent import RunEvent
from rich.console import Console
from rich.markdown import Markdown
from rich.text import Text

MODEL_ID = "gemma4:e2b"
THINK_COMMANDS = {"/think", "/thinking"}
THINKING_ENABLED_BY_DEFAULT = True
ESCAPE_KEY = "\x1b"
LATEX_SYMBOLS = {
    r"\rightarrow": "->",
    r"\to": "->",
    r"\leftarrow": "<-",
    r"\Rightarrow": "=>",
    r"\Leftarrow": "<=",
    r"\leftrightarrow": "<->",
    r"\Leftrightarrow": "<=>",
    r"\alpha": "alpha",
    r"\beta": "beta",
    r"\gamma": "gamma",
    r"\delta": "delta",
    r"\epsilon": "epsilon",
    r"\lambda": "lambda",
    r"\mu": "mu",
    r"\pi": "pi",
    r"\sigma": "sigma",
    r"\theta": "theta",
    r"\omega": "omega",
    r"\times": "x",
    r"\cdot": "*",
    r"\leq": "<=",
    r"\geq": ">=",
    r"\neq": "!=",
    r"\approx": "~=",
}


@dataclass
class TokenUsage:
    input_tokens: int = 0
    thinking_tokens: int = 0
    output_tokens: int = 0
    total_generated_tokens: int = 0
    eval_duration_seconds: float = 0.0
    split_from_logprobs: bool = False


class EscapeKeyReader:
    def __init__(self) -> None:
        self._terminal_attrs: Optional[list[Any]] = None

    def __enter__(self) -> "EscapeKeyReader":
        if os.name == "nt" or not sys.stdin.isatty():
            return self

        try:
            import termios
            import tty

            self._terminal_attrs = termios.tcgetattr(sys.stdin)
            tty.setcbreak(sys.stdin.fileno())
        except (ImportError, OSError):
            self._terminal_attrs = None
        return self

    def __exit__(self, *_: Any) -> None:
        if self._terminal_attrs is None:
            return

        try:
            import termios

            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self._terminal_attrs)
        except (ImportError, OSError):
            pass

    def pressed(self) -> bool:
        if os.name == "nt":
            return self._windows_escape_pressed()
        return self._posix_escape_pressed()

    def _windows_escape_pressed(self) -> bool:
        try:
            import msvcrt
        except ImportError:
            return False

        escape_pressed = False
        try:
            while msvcrt.kbhit():
                key = msvcrt.getwch()
                if key == ESCAPE_KEY:
                    escape_pressed = True
                elif key in {"\x00", "\xe0"} and msvcrt.kbhit():
                    msvcrt.getwch()
        except OSError:
            return False
        return escape_pressed

    def _posix_escape_pressed(self) -> bool:
        if not sys.stdin.isatty():
            return False

        try:
            import select
        except ImportError:
            return False

        escape_pressed = False
        try:
            while select.select([sys.stdin], [], [], 0)[0]:
                key = sys.stdin.read(1)
                if key == ESCAPE_KEY:
                    escape_pressed = True
        except OSError:
            return False
        return escape_pressed


class OllamaThinking(Ollama):
    """Small adapter that exposes Ollama's `message.thinking` through Agno."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.last_token_usage = TokenUsage()

    @staticmethod
    def _get(data: Any, key: str, default: Any = None) -> Any:
        return (
            data.get(key, default)
            if hasattr(data, "get")
            else getattr(data, key, default)
        )

    def reset_token_usage(self) -> None:
        self.last_token_usage = TokenUsage()

    def _record_token_usage(self, response: Any) -> None:
        message = self._get(response, "message") or {}
        thinking = self._get(message, "thinking")
        content = self._get(message, "content")
        token_count = len(self._get(response, "logprobs") or [])

        if token_count:
            self.last_token_usage.split_from_logprobs = True
            if thinking:
                self.last_token_usage.thinking_tokens += token_count
            elif content:
                self.last_token_usage.output_tokens += token_count

        if not self._get(response, "done"):
            return

        input_tokens = self._get(response, "prompt_eval_count") or 0
        generated_tokens = self._get(response, "eval_count") or 0
        eval_duration = self._get(response, "eval_duration") or 0

        self.last_token_usage.input_tokens = input_tokens
        self.last_token_usage.total_generated_tokens = generated_tokens
        self.last_token_usage.eval_duration_seconds = eval_duration / 1_000_000_000

        if self.last_token_usage.split_from_logprobs:
            self.last_token_usage.output_tokens = max(
                self.last_token_usage.output_tokens,
                generated_tokens - self.last_token_usage.thinking_tokens,
            )
        else:
            self.last_token_usage.output_tokens = generated_tokens

    def _parse_provider_response(self, response: Any) -> ModelResponse:
        model_response = super()._parse_provider_response(response)
        message = self._get(response, "message") or {}
        thinking = self._get(message, "thinking")

        if thinking:
            model_response.reasoning_content = thinking.strip()

        self._record_token_usage(response)
        return model_response

    def _parse_provider_response_delta(self, response: Any) -> ModelResponse:
        model_response = super()._parse_provider_response_delta(response)
        message = self._get(response, "message") or {}
        thinking = self._get(message, "thinking")

        if thinking:
            model_response.reasoning_content = thinking

        self._record_token_usage(response)
        return model_response


def format_thinking_status(thinking_enabled: bool) -> str:
    status = "attiva" if thinking_enabled else "disattivata"
    return f"Modalita thinking {status}."


def handle_thinking_command(command: str, thinking_enabled: bool) -> bool:
    parts = command.lower().split()

    if len(parts) == 1:
        thinking_enabled = not thinking_enabled
    elif len(parts) == 2 and parts[1] in {"on", "enable", "enabled", "true", "1"}:
        thinking_enabled = True
    elif len(parts) == 2 and parts[1] in {"off", "disable", "disabled", "false", "0"}:
        thinking_enabled = False
    elif len(parts) == 2 and parts[1] in {"status", "stato"}:
        print(format_thinking_status(thinking_enabled))
        return thinking_enabled
    else:
        print("Uso: /think [on|off|status]. Senza argomenti alterna la modalita.")
        return thinking_enabled

    print(format_thinking_status(thinking_enabled))
    return thinking_enabled


def set_thinking_mode(agent: Agent, thinking_enabled: bool) -> None:
    if agent.model is not None:
        agent.model.request_params = {"think": thinking_enabled, "logprobs": True}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Chat demo with Agno, Ollama, and thinking mode."
    )
    parser.add_argument(
        "--model",
        default=MODEL_ID,
        help=f"Modello Ollama da usare. Default: {MODEL_ID}",
    )
    return parser.parse_args()


def create_agent(model_id: str) -> Agent:
    return Agent(
        model=OllamaThinking(id=model_id),
        markdown=True,
        events_to_skip=[],
    )


def print_section_title(console: Console, title: str, style: str) -> None:
    console.print(Text(title, style=style))


def normalize_latex(content: str) -> str:
    normalized = content
    for latex, replacement in LATEX_SYMBOLS.items():
        normalized = normalized.replace(latex, replacement)

    normalized = re.sub(r"\\\((.*?)\\\)", r"\1", normalized, flags=re.DOTALL)
    normalized = re.sub(r"\\\[(.*?)\\\]", r"\1", normalized, flags=re.DOTALL)
    normalized = re.sub(r"\$(.*?)\$", r"\1", normalized, flags=re.DOTALL)

    return normalized


def print_markdown_block(
    console: Console, content: str, style: Optional[str] = None
) -> None:
    console.print(Markdown(normalize_latex(content)), style=style)


def emit_markdown_chunks(
    console: Console, buffer: str, style: Optional[str] = None
) -> str:
    split_at = max(buffer.rfind("\n\n"), buffer.rfind("\n- "), buffer.rfind("\n1. "))
    if split_at <= 0:
        return buffer

    ready = buffer[:split_at].strip()
    remaining = buffer[split_at:].lstrip()

    if ready:
        print_markdown_block(console, ready, style=style)

    return remaining


def format_usage(token_usage: TokenUsage, elapsed: float, ttft: Optional[float]) -> str:
    generated_tokens = (
        token_usage.total_generated_tokens
        or token_usage.thinking_tokens + token_usage.output_tokens
    )
    generation_seconds = token_usage.eval_duration_seconds

    if generation_seconds <= 0:
        generation_seconds = elapsed - (ttft or 0.0)

    tps = generated_tokens / generation_seconds if generation_seconds > 0 else 0.0
    ttft_text = f"{ttft:.2f}s" if ttft is not None else "-"

    return (
        f"Input: {token_usage.input_tokens} | "
        f"Thinking: {token_usage.thinking_tokens} | "
        f"Output: {token_usage.output_tokens} | "
        f"Output totale: {token_usage.total_generated_tokens} | "
        f"Elapsed: {elapsed:.2f}s | "
        f"TTFT: {ttft_text} | "
        f"TPS: {tps:.2f}"
    )


def current_token_usage(
    agent: Agent, final_run_output: Optional[RunOutput]
) -> TokenUsage:
    token_usage = getattr(agent.model, "last_token_usage", TokenUsage())

    if final_run_output is None or final_run_output.metrics is None:
        return token_usage

    token_usage.input_tokens = (
        token_usage.input_tokens or final_run_output.metrics.input_tokens
    )
    token_usage.total_generated_tokens = (
        token_usage.total_generated_tokens or final_run_output.metrics.output_tokens
    )
    token_usage.output_tokens = (
        token_usage.output_tokens or final_run_output.metrics.output_tokens
    )
    return token_usage


def close_stream(stream: Any) -> None:
    close = getattr(stream, "close", None)
    if callable(close):
        close()


def render_chat_response(agent: Agent, user_input: str, thinking_enabled: bool) -> None:
    if hasattr(agent.model, "reset_token_usage"):
        agent.model.reset_token_usage()

    console = Console()
    response_buffer = ""
    thinking_buffer = ""
    response_started = False
    thinking_started = False
    interrupted = False
    final_run_output: Optional[RunOutput] = None
    started_at = perf_counter()
    ttft: Optional[float] = None

    console.print()
    print_section_title(console, "You", "bold cyan")
    print_markdown_block(console, user_input)

    stream = agent.run(
        input=user_input,
        stream=True,
        stream_events=True,
        yield_run_output=True,
    )

    try:
        with EscapeKeyReader() as escape_reader:
            for event in stream:
                if escape_reader.pressed():
                    interrupted = True
                    close_stream(stream)
                    break

                elapsed = perf_counter() - started_at

                if isinstance(event, RunOutput):
                    final_run_output = event
                    continue

                event_name = getattr(event, "event", None)
                if event_name != RunEvent.run_content:
                    continue

                reasoning_delta = getattr(event, "reasoning_content", None)
                content_delta = getattr(event, "content", None)

                if reasoning_delta and thinking_enabled:
                    if ttft is None:
                        ttft = elapsed
                    if not thinking_started:
                        print_section_title(console, "\nThinking", "dim italic")
                        thinking_started = True
                    thinking_buffer += reasoning_delta
                    thinking_buffer = emit_markdown_chunks(
                        console, thinking_buffer, style="dim"
                    )

                if isinstance(content_delta, str) and content_delta:
                    if ttft is None:
                        ttft = elapsed
                    if not response_started:
                        if thinking_started and thinking_buffer.strip():
                            print_markdown_block(
                                console, thinking_buffer.strip(), style="dim"
                            )
                            thinking_buffer = ""
                        print_section_title(console, "\nResponse", "bold green")
                        response_started = True
                    response_buffer += content_delta
                    response_buffer = emit_markdown_chunks(console, response_buffer)
    finally:
        if interrupted:
            close_stream(stream)

    if thinking_started and thinking_buffer.strip():
        print_markdown_block(console, thinking_buffer.strip(), style="dim")

    if response_started and response_buffer.strip():
        print_markdown_block(console, response_buffer.strip())
    elif not response_started and not interrupted:
        print_section_title(console, "\nResponse", "bold green")
        console.print("_Nessun contenuto ricevuto._", style="dim")

    if interrupted:
        console.print(Text("\nGenerazione interrotta con ESC.", style="yellow"))

    elapsed = perf_counter() - started_at
    usage = format_usage(current_token_usage(agent, final_run_output), elapsed, ttft)
    console.print(Text(f"\n{usage}", style="dim"))


def main() -> None:
    args = parse_args()
    agent = create_agent(args.model)
    thinking_enabled = THINKING_ENABLED_BY_DEFAULT
    set_thinking_mode(agent, thinking_enabled)

    print(f"Model: {args.model}")
    print("Comandi: /think [on|off|status], ESC durante la generazione, exit, quit")
    print(format_thinking_status(thinking_enabled))

    try:
        while True:
            user_input = input(">> ")
            command = user_input.strip()
            command_name = command.lower().split(maxsplit=1)[0] if command else ""

            if not command:
                continue
            if command.lower() in {"exit", "quit"}:
                print("Exiting the agent.")
                break
            if command_name in THINK_COMMANDS:
                thinking_enabled = handle_thinking_command(command, thinking_enabled)
                set_thinking_mode(agent, thinking_enabled)
                continue

            set_thinking_mode(agent, thinking_enabled)
            render_chat_response(agent, user_input, thinking_enabled)
    except KeyboardInterrupt:
        print("\nInterruzione richiesta. Uscita.")


if __name__ == "__main__":
    main()
