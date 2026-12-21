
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

## 8. Retrieval Evaluation(Preliminary Baseline)
A quick sample evaluation was run on the `docling_hybrid` strategy across 12 financial QA items (tables, text, numerical, and conceptual questions) using Top-K retrieval logs:

- **Hit@3:** 12/12 (100%)
- **Hit@5:** 12/12 (100%)
- **MRR:** ~0.958 (11 questions at rank 1, Q009 at rank 2)
- **Qualitative check (Q001–Q005):** Relevant table and prose chunks were retrieved at rank 1 (e.g., `page_118__page_118_chunk_0003` for pro-forma revenue/net income, `page_18__page_18_chunk_0002` for fuel sensitivity).

*Note:* End-to-end answer accuracy, reranking, and full RAGAS metrics, where the complete pipeline will be evaluated.



## 10. Limitations

- Page metadata availability differs by strategy.
- Large tables may require specialized splitting.
- Retrieval performance depends on the embedding model.
- Evaluation results are limited to the selected documents
  and questions.
