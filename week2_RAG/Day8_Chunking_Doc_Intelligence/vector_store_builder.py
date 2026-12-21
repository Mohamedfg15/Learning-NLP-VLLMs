from pathlib import Path
import hashlib
import json
import re
import numpy as np
import yaml

import chromadb
from tqdm import tqdm

from docling.document_converter import DocumentConverter
from docling.chunking import HybridChunker
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer
from docling_core.transforms.chunker.tokenizer.huggingface import (
    HuggingFaceTokenizer,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter


class ConfigLoader:
    def __init__(self, config_path):
        self.config_path = Path(config_path)
        if not self.config_path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")

        with open(self.config_path, "r", encoding="utf-8") as file:
            self.config = yaml.safe_load(file)

    def get(self, *keys, default=None):
        value = self.config
        for key in keys:
            if not isinstance(value, dict) or key not in value:
                return default
            value = value[key]
        return value


class DocumentParser:
    def __init__(self, config):
        self.config = config
        self.converter = DocumentConverter()
        self.input_dir = Path(config.get("paths", "input_dir"))
        self.parsed_dir = Path(config.get("paths", "parsed_dir"))
        self.parsed_dir.mkdir(parents=True, exist_ok=True)

    def parse_pdf(self, pdf_path):
        result = self.converter.convert(source=str(pdf_path))
        doc = result.document
        file_stem = pdf_path.stem

        if self.config.get("parsing", "export_markdown", default=False):
            markdown_path = self.parsed_dir / f"{file_stem}.md"
            markdown_path.write_text(doc.export_to_markdown(), encoding="utf-8")

        if self.config.get("parsing", "export_json", default=False):
            json_path = self.parsed_dir / f"{file_stem}.json"
            doc.save_as_json(json_path)

        return doc

    def parse_directory(self):
        pdf_files = sorted(self.input_dir.glob("*.pdf"))
        if not pdf_files:
            raise FileNotFoundError(f"No PDF files found in {self.input_dir}")

        documents = []
        for pdf_path in tqdm(pdf_files, desc="Parsing PDFs"):
            try:
                doc = self.parse_pdf(pdf_path)
                documents.append({
                    "source": pdf_path.name,
                    "document_id": pdf_path.stem,
                    "document": doc,
                })
            except Exception as error:
                print(f"Failed to parse {pdf_path.name}: {error}")

        return documents


def build_chunk(
    text,
    source,
    document_id,
    chunk_index,
    strategy,
    page_numbers=None,
    section=None,
    is_table=False,
    table_title=None,
):
    chunk_id = hashlib.sha256(
        (source + str(chunk_index) + text).encode("utf-8")
    ).hexdigest()[:20]

    metadata = {
        "source": source,
        "document_id": document_id,
        "chunk_index": chunk_index,
        "chunking_strategy": strategy,
        "page_numbers": ",".join(map(str, page_numbers)) if page_numbers else "",
        "section": section or "",
        "is_table": bool(is_table),
        "table_title": table_title or "",
    }

    return {
        "id": chunk_id,
        "text": text,
        "metadata": metadata,
    }


def split_markdown_blocks(markdown_text):
    lines = markdown_text.splitlines()
    blocks = []
    current = []

    for line in lines:
        if line.strip():
            current.append(line)
        elif current:
            blocks.append("\n".join(current))
            current = []

    if current:
        blocks.append("\n".join(current))

    return blocks


def is_markdown_table(block):
    lines = block.splitlines()
    return len(lines) >= 2 and all(
        line.strip().startswith("|") for line in lines
    )


class ChunkingEngine:
    def __init__(self, config):
        self.config = config
        self.strategy = config.get("chunking", "strategy")
        self.semantic_model = None
        self._docling_chunker = None

        if self.strategy == "semantic":
            semantic_model_name = config.get(
                "chunking", "semantic", "model_name"
            )
            self.semantic_model = SentenceTransformer(semantic_model_name)

        elif self.strategy == "document_aware":
            settings = config.get("chunking", "document_aware")
            hf_tokenizer = AutoTokenizer.from_pretrained(
                settings["embedding_tokenizer"]
            )
            tokenizer = HuggingFaceTokenizer(
                tokenizer=hf_tokenizer,
                max_tokens=settings["max_tokens"],
            )
            self._docling_chunker = HybridChunker(
                tokenizer=tokenizer,
                merge_peers=settings.get("merge_peers", True),
                repeat_table_header=settings.get("repeat_table_header", True),
            )

    def create_chunks(self, document, source, document_id):
        if self.strategy == "fixed":
            return self.fixed_chunking(document, source, document_id)
        if self.strategy == "recursive":
            return self.recursive_chunking(document, source, document_id)
        if self.strategy == "semantic":
            return self.semantic_chunking(document, source, document_id)
        if self.strategy == "document_aware":
            return self.document_aware_chunking(document, source, document_id)
        raise ValueError(f"Unsupported strategy: {self.strategy}")

    def fixed_chunking(self, document, source, document_id):
        markdown = document.export_to_markdown()
        settings = self.config.get("chunking", "fixed")
        chunk_size = settings["chunk_size"]
        overlap = settings["overlap"]

        if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
            raise ValueError("Invalid fixed chunk settings.")

        blocks = split_markdown_blocks(markdown)
        chunks = []
        current_text = ""

        def save_chunk(text):
            if not text.strip():
                return
            chunks.append(
                build_chunk(
                    text=text,
                    source=source,
                    document_id=document_id,
                    chunk_index=len(chunks),
                    strategy="fixed",
                    is_table=is_markdown_table(text),
                )
            )

        for block in blocks:
            if is_markdown_table(block):
                if current_text.strip():
                    save_chunk(current_text.strip())
                    current_text = ""
                save_chunk(block)
                continue

            if len(block) > chunk_size:
                if current_text.strip():
                    save_chunk(current_text.strip())
                    current_text = ""
                start = 0
                while start < len(block):
                    save_chunk(block[start : start + chunk_size])
                    start += chunk_size - overlap
                continue

            candidate = f"{current_text}\n\n{block}".strip()
            if len(candidate) > chunk_size:
                if current_text.strip():
                    save_chunk(current_text.strip())
                current_text = block
            else:
                current_text = candidate

        if current_text.strip():
            save_chunk(current_text.strip())

        return chunks

    def recursive_chunking(self, document, source, document_id):
        markdown = document.export_to_markdown()
        settings = self.config.get("chunking", "recursive")
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings["chunk_size"],
            chunk_overlap=settings["overlap"],
            separators=["\n\n", "\n", ". ", " ", ""],
        )

        blocks = split_markdown_blocks(markdown)
        chunks = []

        for block in blocks:
            pieces = [block] if is_markdown_table(block) else splitter.split_text(block)
            for piece in pieces:
                if not piece.strip():
                    continue
                chunks.append(
                    build_chunk(
                        text=piece,
                        source=source,
                        document_id=document_id,
                        chunk_index=len(chunks),
                        strategy="recursive",
                        is_table=is_markdown_table(piece),
                    )
                )

        return chunks

    def semantic_chunking(self, document, source, document_id):
        markdown = document.export_to_markdown()
        settings = self.config.get("chunking", "semantic")
        threshold = settings["similarity_threshold"]
        max_sentences = settings["max_sentences"]

        blocks = split_markdown_blocks(markdown)
        chunks = []

        for block in blocks:
            if is_markdown_table(block):
                chunks.append(
                    build_chunk(
                        text=block,
                        source=source,
                        document_id=document_id,
                        chunk_index=len(chunks),
                        strategy="semantic",
                        is_table=True,
                    )
                )
                continue

            sentences = [
                s.strip()
                for s in re.split(r"(?<=[.!?])\s+", block.strip())
                if s.strip()
            ]
            if not sentences:
                continue

            embeddings = self.semantic_model.encode(
                sentences, normalize_embeddings=True
            )
            current_group = [sentences[0]]

            for i in range(1, len(sentences)):
                similarity = float(np.dot(embeddings[i - 1], embeddings[i]))
                if similarity < threshold or len(current_group) >= max_sentences:
                    chunks.append(
                        build_chunk(
                            text=" ".join(current_group),
                            source=source,
                            document_id=document_id,
                            chunk_index=len(chunks),
                            strategy="semantic",
                        )
                    )
                    current_group = [sentences[i]]
                else:
                    current_group.append(sentences[i])

            if current_group:
                chunks.append(
                    build_chunk(
                        text=" ".join(current_group),
                        source=source,
                        document_id=document_id,
                        chunk_index=len(chunks),
                        strategy="semantic",
                    )
                )

        return chunks

    def document_aware_chunking(self, document, source, document_id):
        chunker = self._docling_chunker
        docling_chunks = list(chunker.chunk(dl_doc=document))
        chunks = []

        for index, chunk in enumerate(docling_chunks):
            raw_text = chunk.text
            embedding_text = chunker.contextualize(chunk=chunk)
            metadata = chunk.meta

            headings = getattr(metadata, "headings", None) or []
            captions = getattr(metadata, "captions", None) or []
            doc_items = getattr(metadata, "doc_items", None) or []

            section = " > ".join(str(item) for item in headings)
            table_title = " ".join(str(item) for item in captions)

            page_numbers = set()
            labels = []

            for item in doc_items:
                labels.append(str(getattr(item, "label", "")))
                for provenance in getattr(item, "prov", None) or []:
                    page_no = getattr(provenance, "page_no", None)
                    if page_no is not None:
                        page_numbers.add(int(page_no))

            is_table = any("table" in label.lower() for label in labels)

            chunk_record = build_chunk(
                text=raw_text,
                source=source,
                document_id=document_id,
                chunk_index=index,
                strategy="document_aware",
                page_numbers=sorted(page_numbers),
                section=section,
                is_table=is_table,
                table_title=table_title,
            )
            chunk_record["embedding_text"] = embedding_text
            chunks.append(chunk_record)

        return chunks


def save_chunks(chunks, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(chunks, file, ensure_ascii=False, indent=4)


class EmbeddingEngine:
    def __init__(self, config):
        self.config = config
        model_name = config.get("embedding", "model_name")
        self.batch_size = config.get("embedding", "batch_size", default=32)
        self.normalize = config.get("embedding", "normalize_embeddings", default=True)
        self.model = SentenceTransformer(model_name)

    def embed_documents(self, chunks):
        texts = [chunk.get("embedding_text", chunk["text"]) for chunk in chunks]
        return self.model.encode_document(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=self.normalize,
            show_progress_bar=True,
        )

    def embed_query(self, query):
        return self.model.encode_query(query, normalize_embeddings=self.normalize)


class VectorStore:
    def __init__(self, config):
        self.config = config
        db_path = config.get("paths", "chroma_dir")
        self.client = chromadb.PersistentClient(path=db_path)
        self.collection_name = config.get("vector_store", "collection_name")
        self.batch_size = config.get("vector_store", "batch_size", default=100)
        self.collection = self.create_collection()

    def create_collection(self):
        rebuild = self.config.get("vector_store", "rebuild", default=False)
        if rebuild:
            try:
                self.client.delete_collection(name=self.collection_name)
            except Exception:
                pass

        return self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={
                "hnsw:space": self.config.get(
                    "vector_store", "distance_metric", default="cosine"
                )
            },
            embedding_function=None,
        )

    def upsert_chunks(self, chunks, embeddings):
        if len(chunks) != len(embeddings):
            raise ValueError("Chunks and embeddings count mismatch.")

        for start in range(0, len(chunks), self.batch_size):
            end = start + self.batch_size
            batch_chunks = chunks[start:end]
            batch_embeddings = embeddings[start:end]

            self.collection.upsert(
                ids=[chunk["id"] for chunk in batch_chunks],
                documents=[
                    chunk.get("embedding_text", chunk["text"])
                    for chunk in batch_chunks
                ],
                embeddings=[emb.tolist() for emb in batch_embeddings],
                metadatas=[chunk["metadata"] for chunk in batch_chunks],
            )

        print(f"Successfully stored {len(chunks)} chunks.")

    def retrieve(self, query, embedding_engine, top_k=5):
        query_embedding = embedding_engine.embed_query(query)
        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )

        retrieved = []
        for index, chunk_id in enumerate(results["ids"][0]):
            retrieved.append({
                "id": chunk_id,
                "text": results["documents"][0][index],
                "metadata": results["metadatas"][0][index],
                "distance": results["distances"][0][index],
            })
        return retrieved


def main(query=None):
    config = ConfigLoader("config.yaml")

    parser = DocumentParser(config)
    chunker = ChunkingEngine(config)
    embedding_engine = EmbeddingEngine(config)
    vector_store = VectorStore(config)

    documents = parser.parse_directory()
    all_chunks = []

    for item in documents:
        chunks = chunker.create_chunks(
            document=item["document"],
            source=item["source"],
            document_id=item["document_id"],
        )
        all_chunks.extend(chunks)
        print(f"{item['source']}: {len(chunks)} chunks")

    if not all_chunks:
        raise RuntimeError("No chunks were generated.")

    strategy = config.get("chunking", "strategy")
    output_path = Path(config.get("paths", "chunks_dir")) / f"chunks_{strategy}.json"
    save_chunks(all_chunks, output_path)

    embeddings = embedding_engine.embed_documents(all_chunks)
    vector_store.upsert_chunks(all_chunks, embeddings)

    print("\nVector Store is ready.")

    top_k = config.get("retrieval", "top_k", default=5)
    active_query = query if query is not None else config.get("retrieval", "query")
    if not active_query:
        active_query = input("\nEnter your search query: ")

    results = vector_store.retrieve(
        query=active_query,
        embedding_engine=embedding_engine,
        top_k=top_k,
    )

    for rank, result in enumerate(results, start=1):
        print(f"\n===== Result {rank} =====")
        print("ID:", result["id"])
        print("Distance:", result["distance"])
        print("Metadata:", result["metadata"])
        print("Text:", result["text"][:1000])

    retrieval_path = Path("outputs/retrieval_results.json")
    retrieval_path.parent.mkdir(parents=True, exist_ok=True)
    with open(retrieval_path, "w", encoding="utf-8") as file:
        json.dump(results, file, ensure_ascii=False, indent=4)

    print(f"\nRetrieval results saved to {retrieval_path}")


if __name__ == "__main__":
    main()
