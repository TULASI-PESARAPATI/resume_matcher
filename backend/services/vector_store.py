import chromadb
from services.embedding_service import generate_embedding
import uuid
STORE_PATH = "./storage/chroma_db"
COLLECTION = "resumes"

try:
    client = chromadb.PersistentClient(path=STORE_PATH)
    collection = client.get_or_create_collection(COLLECTION)
except Exception as e:
    raise RuntimeError(f"ChromaDB initialization failed: {e}") from e
    
def add_resume(resume_id:str, resume_text:str, filename:str):
    chunks = chunk_text(resume_text)
    if not chunks:
        raise ValueError("Resume text is empty. Cannot create chunks.")
    ids=[]
    embeddings=[]
    documents=[]
    metadatas=[]
    for index,chunk in enumerate(chunks):
        chunk_id = f"{resume_id}_{uuid.uuid4()}"
        ids.append(chunk_id)
        embedding = generate_embedding(chunk)
        if embedding is None:
            raise ValueError(f"Embedding generation failed for chunk {index}")
        embeddings.append(embedding)
        documents.append(chunk)
        metadatas.append({"filename": filename, "chunk_index": index, "resume_id": resume_id})
    collection.add(
    ids=ids,
    embeddings=embeddings,
    documents=documents,
    metadatas=metadatas
    )
    

def search_resumes(query_embedding: list[float], resume_id: str, n_results: int = 3):
    query_call = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results,
        where={"resume_id": resume_id},
        include=["documents", "metadatas", "distances"]
    )
    return query_call



def chunk_text(text,chunk_size=500,overlap=100):
    chunk=[]
    
    for i in range(0,len(text),chunk_size-overlap):
        chunk.append(text[i:i+chunk_size])  
    return chunk

def get_resume_embeddings(resume_id: str):
    results = collection.get(
        where={"resume_id": resume_id},
        include=["embeddings"]
    )
    print("Requested resume_id:", resume_id)
    print("Retrieved IDs:", results.get("ids"))
    print("Retrieved metadata:", results.get("metadatas"))
    print("Total ChromaDB records:", collection.count())
    return results["embeddings"]