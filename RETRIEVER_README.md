# Transcript Retriever

A RAG (Retrieval Augmented Generation) system that loads transcripts, chunks them using `RecursiveCharacterTextSplitter`, embeds them using the `nomic-embed-text` model from Ollama, and stores them in ChromaDB for efficient retrieval.

## Features

- **Transcript Loading**: Automatically loads all `.vtt` (WebVTT) files from the `data/` directory
- **VTT Parsing**: Intelligently extracts text content from WebVTT subtitle files, removing timestamps and metadata
- **Smart Chunking**: Uses `RecursiveCharacterTextSplitter` for intelligent text segmentation with configurable chunk size and overlap
- **Ollama Integration**: Uses the `nomic-embed-text` model from Ollama for high-quality embeddings
- **Vector Storage**: Stores embeddings in ChromaDB for fast similarity search
- **Semantic Retrieval**: Query the system with natural language and get back the most relevant document chunks

## Installation

The project uses `uv` for dependency management. To install:

```bash
uv sync
```

## Usage

### Basic Usage

```python
from src.retriever import TranscriptRetriever

# Initialize the retriever
retriever = TranscriptRetriever(
    data_dir="data",
    chroma_db_path=".chroma",
    chunk_size=1000,
    chunk_overlap=200,
)

# Process transcripts (load, chunk, embed, store)
retriever.process_and_store()

# Query the retriever
results = retriever.query("What is RAG?", n_results=5)

# Print results
for result in results:
    print(f"Score: {result['score']:.4f}")
    print(f"Source: {result['metadata']['source']}")
    print(f"Content: {result['content']}")
```

### Configuration Options

When initializing `TranscriptRetriever`, you can customize:

- **data_dir** (str): Directory containing transcript files (default: "data")
- **chroma_db_path** (str): Path to store ChromaDB (default: ".chroma")
- **chunk_size** (int): Size of text chunks (default: 1000)
- **chunk_overlap** (int): Overlap between chunks for context preservation (default: 200)
- **model_name** (str): Ollama model to use for embeddings (default: "nomic-embed-text")

### Available Methods

#### `load_transcripts() -> dict[str, str]`
Loads all `.txt` files from the data directory and returns a dictionary mapping filenames to content.

#### `process_and_store() -> None`
Loads transcripts, chunks them, generates embeddings, and stores everything in ChromaDB.

#### `query(query_text: str, n_results: int = 5) -> list[dict]`
Queries the retriever and returns the top N most relevant chunks.

Each result dict contains:
- `id`: Document ID
- `content`: The text chunk
- `metadata`: Source file and chunk information
- `score`: Similarity score (0-1)

#### `get_collection_info() -> dict`
Returns information about the stored collection including document count, model used, and configuration.

## Example Output

```
Processing transcripts...
Loaded 1 transcript(s)
Processing sample_transcript.txt: 3 chunks
Total documents stored: 3

Collection Info:
  collection_name: transcripts
  document_count: 3
  model: nomic-embed-text
  chunk_size: 1000
  chunk_overlap: 200

Query: 'How does RAG work?'
Result 1:
  Score: 0.6512
  Source: sample_transcript.txt
  Content: Building effective RAG systems requires careful consideration...
```

## Adding Your Transcripts

1. Place your transcript files in the `data/` directory
2. Ensure they are in `.vtt` (WebVTT) format (UTF-8 encoded)
3. Run `retriever.process_and_store()` to process them

### VTT Format
The retriever automatically parses WebVTT format files and extracts text content while removing:
- WEBVTT header
- Timestamps (e.g., `00:00:00.000 --> 00:00:05.000`)
- NOTE lines and other metadata
- Empty lines

Example VTT structure:
```
WEBVTT

00:00:00.000 --> 00:00:05.000
This is the first subtitle

00:00:05.000 --> 00:00:10.000
This is the second subtitle
```

The retriever extracts: "This is the first subtitle. This is the second subtitle"

## Performance Considerations

- **Chunk Size**: Larger chunks preserve more context but are less specific. Smaller chunks are more precise but may lose context.
- **Chunk Overlap**: Helps maintain context across chunk boundaries. Typical values are 10-20% of chunk size.
- **Embedding Model**: `nomic-embed-text` provides good quality embeddings for general-purpose retrieval. Can be swapped for other Ollama models.
- **ChromaDB**: Persistent storage in `.chroma` directory allows incremental updates without reprocessing.

## Example Script

Run the included example:

```bash
python src/example_usage.py
```

This will load sample data, process it, and demonstrate several queries.
