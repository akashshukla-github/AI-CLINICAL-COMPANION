"""Build the existing retrieval-augmented generation pipeline."""

from src.config import index_name, model_id, require_env


def build_rag_chain():
    """Connect to the model and vector store only when a question is asked."""
    credentials = require_env("PINECONE_API_KEY", "HF_TOKEN")

    from langchain_classic.chains import create_retrieval_chain
    from langchain_classic.chains.combine_documents import create_stuff_documents_chain
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
    from langchain_pinecone import PineconeVectorStore

    from src.helper import download_embeddings
    from src.prompt import system_prompt

    docsearch = PineconeVectorStore.from_existing_index(
        index_name=index_name(),
        embedding=download_embeddings(),
    )
    retriever = docsearch.as_retriever(search_type="similarity", search_kwargs={"k": 3})
    endpoint = HuggingFaceEndpoint(
        repo_id=model_id(),
        task="conversational",
        huggingfacehub_api_token=credentials["HF_TOKEN"],
        temperature=0.3,
        max_new_tokens=512,
    )
    chat_model = ChatHuggingFace(llm=endpoint)
    prompt = ChatPromptTemplate.from_messages(
        [("system", system_prompt), ("human", "{input}")]
    )
    question_answer_chain = create_stuff_documents_chain(chat_model, prompt)
    return create_retrieval_chain(retriever, question_answer_chain)
