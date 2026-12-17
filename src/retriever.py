from pathlib import Path
import re
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
import chromadb
from chromadb.config import Settings


def parse_vtt(content: str) -> str:
    """Parse WebVTT format and extract text content."""
    lines = content.strip().split("\n")
    text_content = []

    for line in lines:
        line = line.strip()
        if not line:
            continue
        if line.startswith("WEBVTT"):
            continue
        if "-->" in line:
            continue
        if line.startswith("NOTE"):
            continue
        if re.match(r"^\d{2}:\d{2}:\d{2}", line):
            continue
        text_content.append(line)

    return "\n".join(text_content)


class TranscriptRetriever:
    """Load transcripts, chunk them,
      embed using Ollama, and store in ChromaDB."""

    def __init__(
        self,
        data_dir: str = "data",
        chroma_db_path: str = ".chroma",
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        model_name: str = "nomic-embed-text",
    ):
        """
        Initialize the retriever.

        Args:
            data_dir: Directory containing transcript files
            chroma_db_path: Path to store ChromaDB
            chunk_size: Size of text chunks
            chunk_overlap: Overlap between chunks
            model_name: Ollama model to use for embeddings
        """
        self.data_dir = Path(data_dir)
        self.chroma_db_path = chroma_db_path
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.model_name = model_name

        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", " ", ""],
        )

        self.embeddings = OllamaEmbeddings(model=model_name)

        settings = Settings( # chroma db settings 
            is_persistent=True,
            persist_directory=chroma_db_path,
            anonymized_telemetry=False,
        )
        self.client = chromadb.Client(settings)
        self.collection = self.client.get_or_create_collection(
            name="transcripts",
            metadata={"hnsw:space": "cosine"},
        )

    def load_transcripts(self) -> dict[str, str]:
        """Load all VTT files from the data directory."""
        transcripts = {}
        if not self.data_dir.exists():
            print(f"Warning: Data directory {self.data_dir} does not exist")
            return transcripts

        for file_path in self.data_dir.glob("**/*.vtt"):
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    vtt_content = f.read()
                    transcripts[file_path.name] = parse_vtt(vtt_content)
            except Exception as e:
                print(f"Error loading {file_path}: {e}")

        print(f"Loaded {len(transcripts)} transcript(s)")
        return transcripts

    def process_and_store(self) -> None:
        """Load transcripts, chunk, embed, and store in ChromaDB."""
        transcripts = self.load_transcripts()

        if not transcripts:
            print("No transcripts to process")
            return

        total_files = len(transcripts)
        print(f"\n[*] Starting to process {total_files} file(s)...\n")

        document_id = 0
        for file_idx, (filename, content) in enumerate(transcripts.items(), 1):
            chunks = self.splitter.split_text(content)
            total_chunks = len(chunks)
            print(f"[{file_idx}/{total_files}] {filename}")
            print(f"    Total chunks to process: {total_chunks}")

            for chunk_idx, chunk in enumerate(chunks, 1):
                doc_id = f"{filename}_{chunk_idx-1}"
                metadata = {
                    "source": filename,
                    "chunk_index": chunk_idx - 1,
                    "total_chunks": total_chunks,
                }

                self.collection.add(
                    ids=[doc_id],
                    documents=[chunk],
                    metadatas=[metadata],
                    embeddings=[self.embeddings.embed_query(chunk)],
                )
                document_id += 1

                if chunk_idx % 10 == 0 or chunk_idx == total_chunks:
                    progress_pct = (chunk_idx / total_chunks) * 100
                    print(f"    [+] Processed chunk {chunk_idx}/{total_chunks} ({progress_pct:.1f}%)")

            print(f"    [OK] Completed {filename}\n")

        print(f"\n{'='*60}")
        print(f"[DONE] Total documents stored: {document_id}")
        print(f"{'='*60}\n")

    def query(self, query_text: str, n_results: int = 5) -> list[dict]:
        """
        Query the retriever.

        Args:
            query_text: The query text
            n_results: Number of results to return

        Returns:
            List of matching documents with scores
        """
        results = self.collection.query(
            query_embeddings=[self.embeddings.embed_query(query_text)],
            n_results=n_results,
        )

        formatted_results = []
        if results and results["ids"] and len(results["ids"]) > 0:
            for doc_id, document, metadata, distance in zip(
                results["ids"][0],
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
            ):
                formatted_results.append(
                    {
                        "id": doc_id,
                        "content": document,
                        "metadata": metadata,
                        "score": 1 - distance,
                    }
                )

        return formatted_results

    def get_collection_info(self) -> dict:
        """Get information about the stored collection."""
        count = self.collection.count()
        return {
            "collection_name": self.collection.name,
            "document_count": count,
            "model": self.model_name,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
        }


if __name__ == "__main__":
    retriever = TranscriptRetriever()
    retriever.process_and_store()

    info = retriever.get_collection_info()
    print("\nCollection Info:")
    for key, value in info.items():
        print(f"  {key}: {value}")

    query = "wht is regression testing"
    print(f"\nQuerying: '{query}'")
    results = retriever.query(query)
    for result in results:
        print(f"  Score: {result['score']:.4f}")
        print(f"  Source: {result['metadata']['source']}")
        print(f"  Content: {result['content']}...\n")
