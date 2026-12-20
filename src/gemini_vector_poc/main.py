from rich.console import Console
from rich.table import Table

from gemini_vector_poc.schemas import DocumentChunk, DocumentMetadata, SearchFilter, SearchResult
from gemini_vector_poc.vector_index import MetadataVectorIndex

console = Console()

def print_results(title: str, results: list[SearchResult]) -> None:
    table = Table(title=title)
    table.add_column("Doc ID", style="cyan")
    table.add_column("Score", justify="right", style="green")
    table.add_column("Metadata", style="yellow")
    table.add_column("Text", style="white", max_width=52)

    for r in results:
        meta = f"{r.metadata.department} | {r.metadata.year} | {r.metadata.access_level}"
        table.add_row(r.doc_id, f"{r.score:.4f}", meta, r.text)

    console.print(table)
    console.print()


def main() -> None:
    index = MetadataVectorIndex()

    docs = [
        DocumentChunk(
            doc_id="HR-2024-OLD",
            text="Diwali bonus policy: Sabhi employees ko 20% Diwali bonus aur ₹10,000 gift voucher milega.",
            metadata=DocumentMetadata(department="hr", year=2024, access_level="public"),
        ),
        DocumentChunk(
            doc_id="HR-2026-NEW",
            text="Updated 2026 Diwali bonus policy: 6 mahine complete karne par 1 month basic salary bonus milega.",
            metadata=DocumentMetadata(department="hr", year=2026, access_level="public"),
        ),
        DocumentChunk(
            doc_id="FIN-2026-SECRET",
            text="Confidential CXO bonus & salary hike plan: Founders aur VP level par 40% performance bonus fix hua hai.",
            metadata=DocumentMetadata(department="finance", year=2026, access_level="confidential"),
        ),
        DocumentChunk(
            doc_id="ENG-2026-PUB",
            text="Production deployment rule: Har Friday shaam 5 PM ke baad cloud release freeze rahega.",
            metadata=DocumentMetadata(department="engineering", year=2026, access_level="public"),
        ),
    ]

    console.print("[bold magenta]Indexing documents via Gemini Cloud Embeddings...[/bold magenta]")
    for doc in docs:
        index.add_document(doc)
    console.print(f"[green]✔ {len(docs)} documents indexed![/green]\n")

    query = "Is saal Diwali bonus aur hike ka kya rule hai?"
    console.print(f"[bold cyan]User Query:[/bold cyan] {query}\n")

    # Test 1: Bina Metadata Filter ke search (Risky!)
    unfiltered = index.search(query=query, top_k=3, flt=None)
    print_results("1. WITHOUT Metadata Filter (Purane & Confidential docs leak ho gaye!)", unfiltered)

    # Test 2: Strict Metadata Filter ke saath search (Production Safe!)
    safe_filter = SearchFilter(department="hr", year=2026, access_level="public")
    filtered = index.search(query=query, top_k=3, flt=safe_filter)
    print_results("2. WITH Metadata Filter (hr | 2026 | public)", filtered)



if __name__ == "__main__":
    main()


