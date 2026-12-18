import os
from typing import TypedDict, List, Dict, Any, Literal
from dotenv import load_dotenv
import psycopg
from pgvector.psycopg import register_vector
from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, START, END

load_dotenv()

def extract_text(content: Any) -> str:
    """Safely extract text whether LangChain returns a str or a list of content blocks."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        return "".join(
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in content
        ).strip()
    return str(content).strip()


# 1. Initialize Models (must match ingestion embedding model & dimensionality)
llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0)
embeddings_model = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001",
    output_dimensionality=768,
)

# 2. Define Graph State
class AgentState(TypedDict):
    question: str
    search_query: str
    documents: List[Dict[str, Any]]
    answer: str
    retries: int

# 3. Structured Output Schema for Document Grading
class GradeDocuments(BaseModel):
    """Binary score for relevance check on retrieved documents."""
    binary_score: Literal["yes", "no"] = Field(
        description="Documents are relevant to the question, 'yes' or 'no'"
    )

# --- GRAPH NODES ---

def retrieve(state: AgentState) -> Dict[str, Any]:
    """Retrieve top 5 chunks from PostgreSQL using cosine similarity."""
    query = state.get("search_query") or state["question"]
    print(f"\n[RETRIEVE] Searching for: '{query}'")
    
    query_vector = embeddings_model.embed_query(query)
    
    results = []
    with psycopg.connect(
        host=os.environ["DB_HOST"],
        port=os.environ["DB_PORT"],
        dbname=os.environ["DB_NAME"],
        user=os.environ["DB_USER"],
        password=os.environ["DB_PASSWORD"],
    ) as conn:
        register_vector(conn)
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT content, metadata, 1 - (embedding <=> %s::vector) AS similarity
                FROM document_chunks
                ORDER BY embedding <=> %s::vector
                LIMIT 5
                """,
                (query_vector, query_vector),
            )
            for content, metadata, similarity in cur.fetchall():
                results.append({
                    "content": content,
                    "metadata": metadata or {},
                    "similarity": round(float(similarity), 4),
                })
                
    print(f"[RETRIEVE] Found {len(results)} chunks.")
    for i, doc in enumerate(results, 1):
        preview = doc["content"].replace("\n", " ")[:80]
        print(f"  [{i}] sim={doc['similarity']} | {preview}...")
    return {"documents": results}


def grade_documents(state: AgentState) -> Dict[str, Any]:
    """Filter out retrieved chunks that are not relevant to the question."""
    print("[GRADE] Evaluating retrieved chunks...")
    question = state["question"]
    documents = state["documents"]
    
    structured_llm_grader = llm.with_structured_output(GradeDocuments)
    
    grade_prompt = ChatPromptTemplate.from_messages([
        ("system", 
         "You are a strict grader assessing relevance of a retrieved document chunk to a user question. "
         "If the chunk contains keyword(s) or semantic meaning useful to answer the question, grade it as 'yes'. "
         "Otherwise, grade it as 'no'."),
        ("human", "Retrieved document:\n\n{document}\n\nUser question: {question}")
    ])
    
    grader = grade_prompt | structured_llm_grader
    
    filtered_docs = []
    for doc in documents:
        score = grader.invoke({"question": question, "document": doc["content"]})
        if score.binary_score == "yes":
            filtered_docs.append(doc)
            
    print(f"[GRADE] Kept {len(filtered_docs)}/{len(documents)} relevant chunks.")
    return {"documents": filtered_docs}


def rewrite_query(state: AgentState) -> Dict[str, Any]:
    """Rewrite the search query to improve vector retrieval."""
    retries = state.get("retries", 0) + 1
    current_query = state.get("search_query") or state["question"]
    print(f"[REWRITE] Attempt {retries}: Improving search query...")
    
    rewrite_prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are a search query optimizer. The previous search query did not return relevant documents. "
         "Rewrite the query using synonyms, clearer terminology, or broader concepts to improve semantic search. "
         "Return ONLY the rewritten search string, nothing else."),
        ("human", "Original user question: {question}\nFailed search query: {current_query}")
    ])
    
    rewriter = rewrite_prompt | llm
    response = rewriter.invoke({
        "question": state["question"],
        "current_query": current_query
    })
    
    new_query = extract_text(response.content)
    return {"search_query": new_query, "retries": retries}


def generate(state: AgentState) -> Dict[str, Any]:
    """Generate the final answer strictly grounded in relevant chunks with citations."""
    print("[GENERATE] Writing final answer...")
    documents = state["documents"]
    
    if not documents:
        return {
            "answer": "No encontré información suficiente en los documentos cargados para responder a esta pregunta."
        }
        
    # Format context with explicit source & section metadata for citations
    formatted_context = []
    for i, doc in enumerate(documents, 1):
        meta = doc["metadata"]
        source = meta.get("source", "Documento desconocido")
        sections = " > ".join(
            [meta[k] for k in ("H1", "H2", "H3") if k in meta and meta[k]]
        )
        header = f"[Fuente {i}: {source}" + (f" | Sección: {sections}]" if sections else "]")
        formatted_context.append(f"{header}\n{doc['content']}")
        
    context_str = "\n\n---\n\n".join(formatted_context)
    
    rag_prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are a precise document assistant. Answer the user's question using ONLY the provided context. "
         "Do not use outside knowledge or assume facts not stated in the text. "
         "Cite your sources inline using the exact document name and section provided in brackets, e.g., [ejemplo.pdf | Sección: ...]. "
         "Respond in the same language as the user's question."),
        ("human", "Context:\n{context}\n\nQuestion: {question}")
    ])
    
    rag_chain = rag_prompt | llm
    response = rag_chain.invoke({"context": context_str, "question": state["question"]})
    
    return {"answer": extract_text(response.content)}

# --- CONDITIONAL ROUTING ---

def decide_to_generate(state: AgentState) -> Literal["generate", "rewrite_query"]:
    """Route to generation if relevant docs exist or max retries (2) reached."""
    if state["documents"]:
        return "generate"
    if state.get("retries", 0) >= 2:
        print("[ROUTER] Max retries reached. Proceeding to fallback response.")
        return "generate"
    return "rewrite_query"

# --- BUILD GRAPH ---

workflow = StateGraph(AgentState)

workflow.add_node("retrieve", retrieve)
workflow.add_node("grade_documents", grade_documents)
workflow.add_node("rewrite_query", rewrite_query)
workflow.add_node("generate", generate)

workflow.add_edge(START, "retrieve")
workflow.add_edge("retrieve", "grade_documents")
workflow.add_conditional_edges(
    "grade_documents",
    decide_to_generate,
    {
        "generate": "generate",
        "rewrite_query": "rewrite_query",
    },
)
workflow.add_edge("rewrite_query", "retrieve")
workflow.add_edge("generate", END)

app = workflow.compile()

# --- CLI TEST RUNNER ---

if __name__ == "__main__":
    print("Agente de Documentos listo. Escribe 'salir' para terminar.")
    while True:
        user_input = input("\nPregunta: ").strip()
        if not user_input or user_input.lower() in ("salir", "exit", "quit"):
            break
            
        result = app.invoke({
            "question": user_input,
            "search_query": user_input,
            "documents": [],
            "answer": "",
            "retries": 0,
        })
        
        print("\n" + "=" * 50)
        print("RESPUESTA:\n")
        print(result["answer"])
        print("=" * 50)
