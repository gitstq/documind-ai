"""Command-line interface for DocuMind."""

import json
import sys
from pathlib import Path
from typing import Optional

import click
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table
from rich.tree import Tree

from documind.analyzer import DocumentAnalyzer
from documind.models import Config


console = Console()


def print_banner():
    """Print the DocuMind banner."""
    banner = """
[bold cyan]
╔═══════════════════════════════════════════════════════════╗
║                                                           ║
║   🧠 DocuMind - Intelligent Document Analyzer            ║
║      Knowledge Graph Generation & Insight Extraction     ║
║                                                           ║
╚═══════════════════════════════════════════════════════════╝
[/bold cyan]
    """
    console.print(banner)


@click.group(invoke_without_command=True)
@click.option("--version", is_flag=True, help="Show version information")
@click.pass_context
def main(ctx, version):
    """🧠 DocuMind - Intelligent Document Analyzer
    
    Analyze documents, extract key insights, and generate knowledge graphs.
    
    Examples:
        documind analyze document.pdf
        documind analyze document.docx --output results.json
        documind config --provider openai --model gpt-4o-mini
    """
    if version:
        from documind import __version__
        console.print(f"[bold cyan]DocuMind v{__version__}[/bold cyan]")
        return
    
    if ctx.invoked_subcommand is None:
        print_banner()
        console.print("\n[dim]Run 'documind --help' for usage information[/dim]\n")


@main.command()
@click.argument("file_path", type=click.Path(exists=True, path_type=Path))
@click.option("-o", "--output", type=click.Path(path_type=Path), 
              help="Output file path (JSON format)")
@click.option("--format", "output_format", default="rich",
              type=click.Choice(["rich", "json", "markdown", "txt"]),
              help="Output format")
@click.option("--provider", default="ollama",
              type=click.Choice(["ollama", "openai", "anthropic"]),
              help="LLM provider")
@click.option("--model", help="LLM model name")
@click.option("--api-key", help="API key for the LLM provider")
@click.option("--base-url", help="Base URL for the LLM API")
@click.option("--temperature", default=0.3, type=float,
              help="LLM temperature (0.0-1.0)")
@click.option("--include-full-text", is_flag=True,
              help="Include full text in output")
@click.option("--chunk-size", default=1000, type=int,
              help="Text chunk size")
@click.option("--chunk-overlap", default=200, type=int,
              help="Text chunk overlap")
@click.option("--visualize", is_flag=True,
              help="Generate knowledge graph visualization")
@click.option("--viz-output", type=click.Path(path_type=Path),
              help="Knowledge graph visualization output path")
def analyze(
    file_path: Path,
    output: Optional[Path],
    output_format: str,
    provider: str,
    model: Optional[str],
    api_key: Optional[str],
    base_url: Optional[str],
    temperature: float,
    include_full_text: bool,
    chunk_size: int,
    chunk_overlap: int,
    visualize: bool,
    viz_output: Optional[Path],
):
    """📄 Analyze a document and extract insights.
    
    FILE_PATH: Path to the document to analyze (PDF, DOCX, TXT, MD, HTML)
    
    Examples:
        documind analyze report.pdf
        documind analyze article.docx --output analysis.json --format json
        documind analyze book.txt --provider openai --api-key YOUR_KEY
    """
    print_banner()
    
    # Create config
    config = Config(
        llm_provider=provider,
        llm_model=model or ("llama3.2" if provider == "ollama" else "gpt-4o-mini"),
        llm_api_key=api_key,
        llm_base_url=base_url,
        llm_temperature=temperature,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        include_full_text=include_full_text,
    )
    
    # Create analyzer
    analyzer = DocumentAnalyzer(config)
    
    # Analyze document
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        task = progress.add_task(f"[cyan]Analyzing {file_path.name}...", total=None)
        
        try:
            result = analyzer.analyze(file_path)
            progress.update(task, completed=True)
        except Exception as e:
            console.print(f"[bold red]Error:[/bold red] {e}")
            sys.exit(1)
    
    # Output results
    if output_format == "json":
        _output_json(result, output)
    elif output_format == "markdown":
        _output_markdown(result, output)
    elif output_format == "txt":
        _output_text(result, output)
    else:
        _output_rich(result)
    
    # Generate visualization if requested
    if visualize or viz_output:
        viz_path = viz_output or file_path.with_suffix(".kg.png")
        console.print(f"\n[dim]Generating knowledge graph visualization...[/dim]")
        try:
            analyzer.kg_builder.visualize(viz_path, title=f"Knowledge Graph: {file_path.name}")
            console.print(f"[green]✓[/green] Visualization saved to: {viz_path}")
        except Exception as e:
            console.print(f"[yellow]⚠ Could not generate visualization: {e}[/yellow]")


def _output_rich(result):
    """Output results using Rich formatting."""
    # Document Info
    info_table = Table(title="📋 Document Information", show_header=False)
    info_table.add_column("Property", style="cyan")
    info_table.add_column("Value", style="white")
    info_table.add_row("Filename", result.filename)
    info_table.add_row("Type", result.document_type.value.upper())
    info_table.add_row("Size", f"{result.file_size:,} bytes")
    info_table.add_row("Words", f"{result.word_count:,}")
    info_table.add_row("Sentences", f"{result.sentence_count:,}")
    info_table.add_row("Paragraphs", f"{result.paragraph_count:,}")
    info_table.add_row("Processing Time", f"{result.processing_time:.2f}s")
    console.print(info_table)
    
    # Summary
    console.print(Panel(
        result.summary,
        title="📝 Summary",
        border_style="green",
        padding=(1, 2)
    ))
    
    # Key Points
    if result.key_points:
        console.print("\n[bold cyan]🔑 Key Points:[/bold cyan]")
        for i, point in enumerate(result.key_points[:10], 1):
            importance = "★" * int(point.importance * 5)
            console.print(f"  {i}. {point.content} [dim]({importance})[/dim]")
    
    # Keywords
    if result.keywords:
        console.print("\n[bold cyan]🏷️  Keywords:[/bold cyan]")
        keyword_str = ", ".join(result.keywords[:20])
        console.print(f"  {keyword_str}")
    
    # Entities
    if result.entities:
        console.print("\n[bold cyan]👥 Entities:[/bold cyan]")
        entity_table = Table(show_header=True, header_style="bold magenta")
        entity_table.add_column("Name")
        entity_table.add_column("Type")
        entity_table.add_column("Occurrences")
        
        for entity in result.entities[:15]:
            entity_table.add_row(
                entity.name,
                entity.type.value,
                str(len(entity.occurrences))
            )
        console.print(entity_table)
    
    # Knowledge Graph Stats
    kg_stats = result.kg_builder.get_graph_stats()
    console.print(f"\n[bold cyan]🕸️  Knowledge Graph:[/bold cyan]")
    console.print(f"  Nodes: {kg_stats['nodes']}")
    console.print(f"  Edges: {kg_stats['edges']}")
    console.print(f"  Density: {kg_stats.get('density', 0):.3f}")


def _output_json(result, output_path: Optional[Path]):
    """Output results as JSON."""
    json_str = result.to_json(indent=2)
    
    if output_path:
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(json_str)
        console.print(f"[green]✓[/green] Results saved to: {output_path}")
    else:
        console.print(json_str)


def _output_markdown(result, output_path: Optional[Path]):
    """Output results as Markdown."""
    lines = [
        f"# Document Analysis: {result.filename}",
        "",
        "## Document Information",
        "",
        f"- **Filename:** {result.filename}",
        f"- **Type:** {result.document_type.value.upper()}",
        f"- **Size:** {result.file_size:,} bytes",
        f"- **Words:** {result.word_count:,}",
        f"- **Processing Time:** {result.processing_time:.2f}s",
        "",
        "## Summary",
        "",
        result.summary,
        "",
    ]
    
    if result.key_points:
        lines.extend(["## Key Points", ""])
        for i, point in enumerate(result.key_points, 1):
            lines.append(f"{i}. {point.content}")
        lines.append("")
    
    if result.keywords:
        lines.extend(["## Keywords", ""])
        lines.append(", ".join(result.keywords))
        lines.append("")
    
    if result.entities:
        lines.extend(["## Entities", ""])
        lines.append("| Name | Type | Occurrences |")
        lines.append("|------|------|-------------|")
        for entity in result.entities:
            lines.append(f"| {entity.name} | {entity.type.value} | {len(entity.occurrences)} |")
        lines.append("")
    
    markdown = "\n".join(lines)
    
    if output_path:
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(markdown)
        console.print(f"[green]✓[/green] Results saved to: {output_path}")
    else:
        console.print(markdown)


def _output_text(result, output_path: Optional[Path]):
    """Output results as plain text."""
    lines = [
        f"Document Analysis: {result.filename}",
        "=" * 50,
        "",
        f"Type: {result.document_type.value.upper()}",
        f"Size: {result.file_size:,} bytes",
        f"Words: {result.word_count:,}",
        f"Processing Time: {result.processing_time:.2f}s",
        "",
        "Summary:",
        "-" * 40,
        result.summary,
        "",
    ]
    
    if result.key_points:
        lines.extend(["Key Points:", "-" * 40])
        for i, point in enumerate(result.key_points, 1):
            lines.append(f"{i}. {point.content}")
        lines.append("")
    
    if result.keywords:
        lines.extend(["Keywords:", "-" * 40])
        lines.append(", ".join(result.keywords))
        lines.append("")
    
    text = "\n".join(lines)
    
    if output_path:
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(text)
        console.print(f"[green]✓[/green] Results saved to: {output_path}")
    else:
        console.print(text)


@main.command()
@click.option("--provider", type=click.Choice(["ollama", "openai", "anthropic"]),
              help="Default LLM provider")
@click.option("--model", help="Default LLM model")
@click.option("--api-key", help="API key")
@click.option("--base-url", help="API base URL")
@click.option("--temperature", type=float, help="Default temperature")
def config(provider, model, api_key, base_url, temperature):
    """⚙️  Configure DocuMind settings."""
    console.print("[bold cyan]DocuMind Configuration[/bold cyan]\n")
    
    # Load existing config if available
    config_path = Path.home() / ".documind" / "config.json"
    config_data = {}
    if config_path.exists():
        with open(config_path, "r") as f:
            config_data = json.load(f)
    
    # Update with new values
    if provider:
        config_data["llm_provider"] = provider
    if model:
        config_data["llm_model"] = model
    if api_key:
        config_data["llm_api_key"] = api_key
    if base_url:
        config_data["llm_base_url"] = base_url
    if temperature is not None:
        config_data["llm_temperature"] = temperature
    
    # Save config
    config_path.parent.mkdir(parents=True, exist_ok=True)
    with open(config_path, "w") as f:
        json.dump(config_data, f, indent=2)
    
    console.print(f"[green]✓[/green] Configuration saved to: {config_path}")
    
    # Display current config
    console.print("\n[bold]Current Configuration:[/bold]")
    for key, value in config_data.items():
        if "key" in key.lower() and value:
            value = "***" + value[-4:] if len(value) > 4 else "****"
        console.print(f"  {key}: {value}")


@main.command()
def demo():
    """🎯 Run a demo analysis with sample text."""
    print_banner()
    
    sample_text = """
    Artificial Intelligence (AI) has revolutionized numerous industries since its inception. 
    Companies like OpenAI, Google, and Microsoft have invested billions of dollars in AI research 
    and development. In 2023, the global AI market was valued at over $150 billion.
    
    Machine Learning, a subset of AI, enables computers to learn from data without explicit 
    programming. Deep Learning, which uses neural networks with multiple layers, has achieved 
    remarkable success in image recognition, natural language processing, and game playing.
    
    Key figures in AI include Geoffrey Hinton, Yann LeCun, and Yoshua Bengio, who are often 
    referred to as the "Godfathers of AI" for their pioneering work on deep learning. 
    Their research has been fundamental to the current AI revolution.
    
    However, AI also presents challenges including ethical concerns, job displacement, and 
    the potential for misuse. Organizations like the Partnership on AI and the AI Ethics Lab 
    work to address these issues and promote responsible AI development.
    """
    
    console.print("\n[dim]Analyzing sample text about Artificial Intelligence...[/dim]\n")
    
    config = Config()
    analyzer = DocumentAnalyzer(config)
    
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        task = progress.add_task("[cyan]Processing...", total=None)
        result = analyzer.analyze_text(sample_text, "demo.txt")
        progress.update(task, completed=True)
    
    _output_rich(result)


if __name__ == "__main__":
    main()
