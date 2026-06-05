# Project README: Evaluation of Fixed-Length and Semantic Chunking in RAG

This notebook evaluates the impact of different document chunking strategies (fixed-length vs. semantic) on the performance of Retrieval-Augmented Generation (RAG) systems. The goal is to understand how chunking influences retrieval quality and the final answer synthesis by an LLM.

## Table of Contents

1.  [Introduction](#introduction)
2.  [Environment Setup](#environment-setup)
3.  [PDF Parsing and Chunking](#pdf-parsing-and-chunking)
    *   [Fixed-Length Chunking](#fixed-length-chunking)
    *   [Semantic Chunking](#semantic-chunking)
4.  [Corpus Construction and FAISS Indexing](#corpus-construction-and-faiss-indexing)
5.  [Chunk Distribution Analysis](#chunk-distribution-analysis)
6.  [Dense Retrieval](#dense-retrieval)
7.  [Retrieval-Augmented Generation](#retrieval-augmented-generation)
8.  [Interactive Querying](#interactive-querying)
9.  [Retrieval Metrics](#retrieval-metrics)

---

## Introduction

Retrieval-Augmented Generation (RAG) systems leverage external knowledge bases to improve the factual accuracy and reduce hallucinations in Large Language Models (LLMs). A critical preprocessing step in RAG is **document chunking**, which involves dividing source documents into smaller, retrievable units. This project explores two prominent chunking methods:

*   **Fixed-Length Chunking:** Dividing documents into chunks of a predetermined character length, often with some overlap.
*   **Semantic Chunking:** Grouping sentences or paragraphs based on their semantic similarity to create more coherent and contextually rich chunks.

The effectiveness of a RAG pipeline is heavily influenced by the quality of these chunks. Poor chunking can lead to fragmented information, noise in retrieval, or incomplete context for the LLM.

## Environment Setup

This section outlines the necessary libraries and configurations for running the notebook, including:

*   **PyTorch (CPU-only):** For tensor operations, ensuring reproducibility by avoiding GPU-dependent numerical variability.
*   **Sentence-Transformers:** For generating dense semantic embeddings.
*   **FAISS:** For efficient similarity search over high-dimensional vector spaces.
*   **PyMuPDF:** For robust PDF text extraction.
*   **OpenAI:** For the language model used in the final generation stage.

API keys (e.g., `OPENAI_API_KEY`) should be set as environment variables.

## PDF Parsing and Chunking

This section details how PDF documents are loaded and processed into chunks using two different strategies:

### Fixed-Length Chunking

Documents are broken down into chunks of a specified `chunk_size` with a defined `overlap` to maintain context across chunk boundaries. This method is straightforward but may split semantically related content.

### Semantic Chunking

This method uses sentence embeddings to group semantically similar sentences into chunks. Boundaries are determined by a `sim_threshold`, `min_sents`, `max_sents`, and `max_chars` to ensure chunks are coherent and within reasonable length limits.

## Corpus Construction and FAISS Indexing

After chunking, the text chunks are converted into numerical vector embeddings using a `SentenceTransformer` model. These embeddings are then stored in a FAISS index, which enables fast and efficient similarity search during retrieval.

## Chunk Distribution Analysis

This section provides statistics on the generated chunks for both fixed-length and semantic chunking methods, including:

*   Total count of chunks.
*   Average, standard deviation, minimum, and maximum chunk lengths.

This analysis helps understand the characteristics of the chunked data.

## Dense Retrieval

This section implements the retrieval mechanism using the FAISS index. Given a query, it retrieves the `k` most similar chunks from the indexed corpus. The `retrieve_from_query` function returns a list of hits, including their rank, score, document ID, and the text content.

## Retrieval-Augmented Generation

This component integrates the retrieved context with an OpenAI language model to generate an answer to a given question. It includes `RAG_INSTRUCTIONS` to guide the model in providing concise, contextualized, and cited answers.

## Interactive Querying

This section provides an interactive way to test the RAG system with a sample question. It demonstrates:

1.  Embedding the query.
2.  Retrieving relevant chunks using both fixed-length and semantic indexing.
3.  Generating answers based on the retrieved context from both chunking methods.

## Retrieval Metrics

This section introduces quantitative metrics to evaluate the retrieval performance of each chunking strategy, including:

*   `mean_topk_score`: The average similarity score of the top-k retrieved chunks.
*   `doc_distribution`: A count of the `doc_id`s present in the retrieved chunks, indicating document diversity in retrieval.

These metrics help compare the effectiveness of fixed-length versus semantic chunking.
