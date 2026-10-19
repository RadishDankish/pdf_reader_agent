import argparse
import sys
from pathlib import Path

from prompt_toolkit import PromptSession
from prompt_toolkit.history import FileHistory
from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.text import Text

from .agent import DocumentAgent
from .config import DOCS_DIR, MODEL_NAME
from .ingest import ingest_file
from .llm import check_key

console = Console()

HELP = """[bold]Commands[/bold]
  /load <file>      ingest a PDF/markdown file (any path, or name inside data/docs)
  /docs             list ingested documents
  /sources          show excerpts behind the last answer
  /summary [doc]    summarize a document (defaults to the first loaded)
  /clear            clear conversation memory
  /model            show current model
  /help             show this help
  /exit             quit"""

BANNER = Panel.fit(
    f"[bold cyan]PDF Reader Agent[/bold cyan] — chat with your documents\n"
    f"[dim]model: {MODEL_NAME} • type /help for commands[/dim]",
    border_style="cyan",
)


def _resolve_doc_path(arg: str) -> Path:
    candidate = Path(arg).expanduser()
    if candidate.exists():
        return candidate
    candidate = DOCS_DIR / arg
    if candidate.exists():
        return candidate
    raise FileNotFoundError(f"file not found: {arg}")


def _print_stream(stream) -> str:
    reply = ""
    with Live(Markdown(""), console=console, vertical_overflow="visible") as live:
        for token in stream:
            reply += token
            live.update(Markdown(reply))
    return reply


def handle_command(agent: DocumentAgent, line: str) -> None:
    parts = line.split(maxsplit=1)
    cmd = parts[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""

    if cmd in ("/exit", "/quit"):
        raise SystemExit(0)
    elif cmd == "/help":
        console.print(HELP)
    elif cmd == "/clear":
        agent.reset()
        console.print("[green]conversation cleared[/green]")
    elif cmd == "/model":
        console.print(f"model: [bold]{MODEL_NAME}[/bold]")
    elif cmd == "/docs":
        sources = agent.retriever.sources()
        if not sources:
            console.print("[yellow]no documents loaded yet — try /load <file.md>[/yellow]")
        for name, count in sources.items():
            console.print(f"  [bold]{name}[/bold] — {count} chunks")
    elif cmd == "/load":
        if not arg:
            console.print("[red]usage: /load <file.pdf|.md|.txt>[/red]")
            return
        try:
            path = _resolve_doc_path(arg)
        except FileNotFoundError as exc:
            console.print(f"[red]{exc}[/red]")
            return
        with console.status(f"ingesting {path.name} …"):
            added, total = ingest_file(path)
        console.print(f"[green]loaded {added} chunks from {path.name} (total in store: {total})[/green]")
    elif cmd == "/sources":
        if not agent.last_hits:
            console.print("[yellow]no previous answer yet[/yellow]")
            return
        for i, hit in enumerate(agent.last_hits, 1):
            body = Text(hit["text"][:600] + ("…" if len(hit["text"]) > 600 else ""))
            console.print(
                Panel(
                    body,
                    title=f"[{i}] {hit['source']} › {hit['heading']} (distance {hit['distance']:.3f})",
                    border_style="dim",
                )
            )
    elif cmd == "/summary":
        sources = list(agent.retriever.sources())
        if not sources:
            console.print("[yellow]nothing to summarize — /load a document first[/yellow]")
            return
        if arg:
            match = next((s for s in sources if arg.lower() in s.lower()), None)
            if not match:
                console.print(f"[red]no loaded document matches '{arg}'[/red]")
                return
        else:
            match = sources[0]
        console.print(f"[dim]summarizing {match} …[/dim]")
        _print_stream(agent.summary_stream(match))
    else:
        console.print(f"[red]unknown command {cmd} — try /help[/red]")


def repl() -> None:
    console.print(BANNER)
    if not check_key():
        console.print("[bold red]OPENROUTER_API_KEY missing.[/bold red] Put your key in the .env file, then restart.")
        sys.exit(1)

    agent = DocumentAgent()
    session = PromptSession(history=FileHistory(str(DOCS_DIR.parent / ".cli_history")))

    total = agent.retriever.total_chunks
    if total:
        console.print(f"[dim]{total} chunks already indexed — /docs to list them[/dim]")
    else:
        console.print("[dim]no documents indexed yet — start with: /load <file.pdf|.md|.txt>[/dim]")

    while True:
        try:
            line = session.prompt("\n❯ ").strip()
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]bye[/dim]")
            break
        if not line:
            continue
        if line.startswith("/"):
            try:
                handle_command(agent, line)
            except SystemExit:
                console.print("[dim]bye[/dim]")
                break
            continue
        try:
            with console.status("[dim]searching documents…[/dim]"):
                hits = agent.retrieve(line)
            _print_stream(agent.answer_stream(line, hits))
        except Exception as exc:
            console.print(f"[red]error: {exc}[/red]")


def one_shot(question: str) -> None:
    agent = DocumentAgent()
    if agent.retriever.total_chunks == 0:
        console.print("[yellow]warning: no documents indexed — answer will be ungrounded[/yellow]")
    with console.status("[dim]working…[/dim]"):
        hits = agent.retrieve(question)
    reply = ""
    for token in agent.answer_stream(question, hits):
        reply += token
    console.print(Markdown(reply))


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    parser = argparse.ArgumentParser(description="Chat with your markdown notes via RAG")
    parser.add_argument("--ask", metavar="QUESTION", help="one-shot mode: answer a question and exit")
    args = parser.parse_args()

    if args.ask:
        if not check_key():
            console.print("[bold red]OPENROUTER_API_KEY missing.[/bold red] Put your key in the .env file first.")
            sys.exit(1)
        one_shot(args.ask)
    else:
        repl()


if __name__ == "__main__":
    main()
