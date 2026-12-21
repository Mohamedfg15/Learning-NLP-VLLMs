
# Day 08 - Document Intelligence, Chunking & Vector Database

## 1. Project Overview

A reusable document ingestion and retrieval pipeline
for financial PDF documents.

The pipeline uses:

- Docling for document parsing.
- Multiple chunking strategies.
- Sentence Transformers for embeddings.
- ChromaDB for vector storage.

## 2. Project Architecture

PDF Documents
    ↓
Docling Parsing
    ↓
Chunking Engine
    ↓
Embedding Engine
    ↓
ChromaDB
    ↓
Top-K Retrieval


## 3. Supported Chunking Strategies

- Fixed Chunking
- Recursive Chunking
- Semantic Chunking
- Document-aware Chunking

## 4. Installation

pip install -r requirements.txt

## 5. Configuration

Edit config.yaml to configure:

- Input directory
- Chunking strategy
- Chunk size and overlap
- Embedding model
- ChromaDB collection
- Retrieval Top-K

## 6. Run

python vector_store_builder.py

## 7. Data Format

Each chunk contains:

- Unique ID
- Original text
- Embedding text
- Source document
- Page information when available
- Section information when available
- Chunking strategy
- Table information

## 8. Retrieval Evaluation

Evaluation is performed separately using:

- Hit@3
- Hit@5
- Manual Context Review

## 9. Experimental Results

Add the actual results from
chunking_strategy_comparison.csv.

## 10. Limitations

- Page metadata availability differs by strategy.
- Large tables may require specialized splitting.
- Retrieval performance depends on the embedding model.
- Evaluation results are limited to the selected documents
  and questions.
