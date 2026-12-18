import os
import json
from pathlib import Path
from dotenv import load_dotenv
import psycopg
from pgvector.psycopg import register_vector
from docling.document_converter import DocumentConverter
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()

# 1. Initialize Embeddings Model
embeddings_model = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001",
    output_dimensionality=768
)

def ingest_pdf(pdf_path: str):
    path = Path(pdf_path)
    print(f"Converting {path.name} with Docling...")
    
    converter = DocumentConverter()
    markdown_text = converter.convert(path).document.export_to_markdown()

    # 2. Split Markdown by headers WITHOUT stripping the headers from the text
    headers_to_split_on = [("#", "H1"), ("##", "H2"), ("###", "H3")]
    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=headers_to_split_on,
        strip_headers=False  # <-- Keeps "## IDIOMAS" inside the chunk text!
    )
    header_chunks = header_splitter.split_text(markdown_text)

    # Merge tiny chunks / cap large ones (~800 chars with 100 char overlap)
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
    )
    chunks = text_splitter.split_documents(header_chunks)
    print(f"Generated {len(chunks)} semantic chunks.")

    # 3. Generate embeddings in batch
    texts = [chunk.page_content for chunk in chunks]
    vectors = embeddings_model.embed_documents(texts)

    # 4. Store in PostgreSQL
    with psycopg.connect(
        host=os.environ["DB_HOST"],
        port=os.environ["DB_PORT"],
        dbname=os.environ["DB_NAME"],
        user=os.environ["DB_USER"],
        password=os.environ["DB_PASSWORD"],
    ) as conn:
        register_vector(conn)
        with conn.cursor() as cur:
            for chunk, vector in zip(chunks, vectors):
                metadata = {**chunk.metadata, "source": path.name}
                cur.execute(
                    """
                    INSERT INTO document_chunks (content, metadata, embedding)
                    VALUES (%s, %s, %s)
                    """,
                    (chunk.page_content, json.dumps(metadata), vector)
                )
        conn.commit()
    print("Ingestion complete!")

if __name__ == "__main__":
    ingest_pdf("data/ejemplo.pdf")
