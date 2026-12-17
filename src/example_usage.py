"""Example usage of the TranscriptRetriever."""

from retriever import TranscriptRetriever


def main():
    retriever = TranscriptRetriever(
        data_dir="data",
        chroma_db_path=".chroma",
        chunk_size=1000,
        chunk_overlap=200,
    )

    print("Processing transcripts...\n")
    retriever.process_and_store()

    print("\nRetriever Statistics:")
    info = retriever.get_collection_info()
    for key, value in info.items():
        print(f"  {key}: {value}")

    queries = [
        "How does RAG work?",
        "What is ChromaDB?",
        "Vector embeddings in retrieval systems",
        "Evaluation metrics for RAG",
        "Ollama embedding models",
    ]

    print("\n" + "=" * 80)
    print("QUERY RESULTS")
    print("=" * 80)

    for query in queries:
        print(f"\n\nQuery: '{query}'")
        print("-" * 80)
        results = retriever.query(query, n_results=3)

        for i, result in enumerate(results, 1):
            print(f"\nResult {i}:")
            print(f"  Score: {result['score']:.4f}")
            print(f"  Source: {result['metadata']['source']}")
            print(f"  Chunk: {result['metadata']['chunk_index']}")
            print(f"  Content Preview: {result['content'][:150]}...")


if __name__ == "__main__":
    main()
