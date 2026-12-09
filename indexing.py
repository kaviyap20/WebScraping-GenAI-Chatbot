
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


def create_faiss_index():

    # Read chunks
    with open("chunks.txt", "r", encoding="utf-8") as file:
        text = file.read()

    chunks = [
        chunk.strip()
        for chunk in text.split("\n\n")
        if chunk.strip()
    ]

    if not chunks:
        raise ValueError("No chunks found. Please scrape a website first.")

    # Load embedding model
    print("Loading embedding model...")

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # Create FAISS database
    print("Creating vector database...")

    vector_store = FAISS.from_texts(
        texts=chunks,
        embedding=embeddings
    )

    # Save database
    vector_store.save_local("faiss_index")

    print("FAISS index created successfully!")

    return True


if __name__ == "__main__":

    create_faiss_index()
