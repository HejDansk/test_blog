---
title: Building a RAG System with LangChain
draft: false
tags:
  - python
  - langchain
  - rag
  - ai
  - tutorial
date: 2026-01-25
---

# Building a RAG System with LangChain

Retrieval-Augmented Generation (RAG) is a powerful technique that combines the benefits of large language models with external knowledge bases. In this guide, we'll explore how to configure the **LangChain** Python library and build a working RAG example.

> [!info] What is RAG?
> RAG enhances LLM responses by retrieving relevant context from external documents before generating answers. This approach reduces hallucinations and enables models to answer questions about private or recent data.

![[images/xkcd1.jpg|RAG Workflow Diagram]]

## Prerequisites

Before we begin, ensure you have the following installed:

- [ ] Python 3.9 or higher
- [ ] pip package manager
- [ ] OpenAI API key (or alternative LLM provider)
- [ ] Basic understanding of [[vector-databases]]

## Installation & Setup

First, let's install the required dependencies:

```bash
# Create a virtual environment
python -m venv langchain-env
source langchain-env/bin/activate  # On Windows: langchain-env\Scripts\activate

# Install core packages
pip install langchain langchain-community langchain-openai
pip install chromadb sentence-transformers
pip install pypdf python-dotenv
```

> [!warning] API Keys
> Never commit your API keys to version control! Use environment variables or `.env` files.

### Environment Configuration

Create a `.env` file in your project root:

```plaintext
OPENAI_API_KEY=your_api_key_here
```

## Architecture Overview

The RAG pipeline consists of several key components:

```mermaid
graph LR
    A[Documents] --> B[Text Splitter]
    B --> C[Embeddings]
    C --> D[Vector Store]
    E[User Query] --> F[Retriever]
    D --> F
    F --> G[LLM]
    G --> H[Response]
```

### Key Components

| Component | Purpose | Example Libraries |
|-----------|---------|-------------------|
| Document Loader | Load various file formats | `PyPDFLoader`, `TextLoader` |
| Text Splitter | Chunk documents into smaller pieces | `RecursiveCharacterTextSplitter` |
| Embeddings | Convert text to vectors | `OpenAIEmbeddings`, `HuggingFaceEmbeddings` |
| Vector Store | Store and search embeddings | `Chroma`, `FAISS`, `Pinecone` |
| LLM | Generate responses | `ChatOpenAI`, `Ollama` |

## Implementation

### Step 1: Document Loading

Let's start by loading and processing documents:

```python
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
import os

# Load documents
loader = TextLoader("data/documentation.txt")
documents = loader.load()

# Split documents into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    length_function=len,
)
chunks = text_splitter.split_documents(documents)

print(f"Created {len(chunks)} document chunks")
```

> [!tip] Chunk Size Matters
> The optimal chunk size depends on your use case. Smaller chunks (500-1000 tokens) work well for Q&A, while larger chunks are better for summarization.

### Step 2: Creating Embeddings & Vector Store

```python
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from dotenv import load_dotenv

load_dotenv()

# Initialize embeddings
embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small"
)

# Create vector store
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="./chroma_db"
)

print("Vector store created successfully!")
```

### Step 3: Building the RAG Chain

Now let's create the retrieval and generation chain:

```python
from langchain_openai import ChatOpenAI
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

# Initialize LLM
llm = ChatOpenAI(
    model="gpt-4",
    temperature=0
)

# Create custom prompt template
template = """Use the following pieces of context to answer the question at the end.
If you don't know the answer, just say that you don't know, don't try to make up an answer.

Context: {context}

Question: {question}

Answer: """

PROMPT = PromptTemplate(
    template=template,
    input_variables=["context", "question"]
)

# Create retrieval chain
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=vectorstore.as_retriever(search_kwargs={"k": 4}),
    chain_type_kwargs={"prompt": PROMPT},
    return_source_documents=True
)
```

### Step 4: Querying the System

```python
# Ask a question
query = "How do I configure LangChain with a custom API endpoint?"
result = qa_chain({"query": query})

print(f"Question: {query}")
print(f"\nAnswer: {result['result']}")
print(f"\nSources: {len(result['source_documents'])} documents used")
```

## Advanced Features

### Similarity Search with Scores

You can retrieve documents with similarity scores to understand retrieval quality:

```python
# Perform similarity search with scores
docs_with_scores = vectorstore.similarity_search_with_score(
    "What is the cost of using GPT-4?",
    k=3
)

for doc, score in docs_with_scores:
    print(f"Score: {score:.4f}")
    print(f"Content: {doc.page_content[:100]}...")
    print("---")
```

### Memory & Conversation

For conversational RAG, add memory to maintain context[^1]:

```python
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationalRetrievalChain

memory = ConversationBufferMemory(
    memory_key="chat_history",
    return_messages=True,
    output_key="answer"
)

conversational_chain = ConversationalRetrievalChain.from_llm(
    llm=llm,
    retriever=vectorstore.as_retriever(),
    memory=memory,
    return_source_documents=True
)

# Have a conversation
response1 = conversational_chain({"question": "What is LangChain?"})
response2 = conversational_chain({"question": "How do I install it?"})
```

## Performance Considerations

The efficiency of RAG systems can be measured using several metrics:

$$
\text{Retrieval Precision} = \frac{\text{Relevant Retrieved Docs}}{\text{Total Retrieved Docs}}
$$

$$
\text{Answer Quality} = f(\text{Relevance}, \text{Groundedness}, \text{Coherence})
$$

> [!note] Evaluation Metrics
> Consider using tools like [[ragas]] or [[trulens]] to evaluate your RAG system's performance systematically.

### Optimization Tips

1. **Embedding Model Selection**: Lighter models like `all-MiniLM-L6-v2` are faster but less accurate than `text-embedding-3-large`
2. **Hybrid Search**: Combine semantic search with keyword search (BM25) for better results
3. **Reranking**: Use a reranker model after initial retrieval to improve relevance
4. **Caching**: Cache frequent queries to reduce API costs

## Complete Example

Here's a complete, runnable example:

```python
#!/usr/bin/env python3
"""
Complete RAG System Example
Author: Your Name
Date: 2026-01-25
"""

from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain.chains import RetrievalQA
from dotenv import load_dotenv

def create_rag_system(file_path: str) -> RetrievalQA:
    """Create a RAG system from a text file."""
    
    # Load and split documents
    loader = TextLoader(file_path)
    documents = loader.load()
    
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    chunks = text_splitter.split_documents(documents)
    
    # Create vector store
    embeddings = OpenAIEmbeddings()
    vectorstore = Chroma.from_documents(chunks, embeddings)
    
    # Create QA chain
    llm = ChatOpenAI(model="gpt-4", temperature=0)
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=vectorstore.as_retriever(),
        return_source_documents=True
    )
    
    return qa_chain

def main():
    load_dotenv()
    
    # Initialize RAG system
    qa_system = create_rag_system("data/documentation.txt")
    
    # Interactive loop
    while True:
        question = input("\nAsk a question (or 'quit' to exit): ")
        if question.lower() == 'quit':
            break
            
        result = qa_system({"query": question})
        print(f"\n{result['result']}")

if __name__ == "__main__":
    main()
```

## Common Pitfalls

> [!danger] Watch Out For
> - **Context Window Limits**: Ensure retrieved chunks fit within your LLM's context window
> - **Embedding Mismatches**: Use the same embedding model for indexing and retrieval
> - **Stale Data**: Remember to update your vector store when source documents change

## Related Topics

- [[vector-databases|Vector Databases]] - Deep dive into storage options
- [[prompt-engineering|Prompt Engineering]] - Crafting better prompts for RAG
- [[llm-evaluation|LLM Evaluation]] - Testing and validating your system
- [[langchain-agents|LangChain Agents]] - Building autonomous AI agents

## Resources

- [LangChain Documentation](https://python.langchain.com/)
- [OpenAI Embeddings Guide](https://platform.openai.com/docs/guides/embeddings)
- [Chroma Documentation](https://docs.trychroma.com/)

---

[^1]: Memory components can significantly increase token usage and costs. Monitor your usage carefully when implementing conversational features.

*Last updated: January 25, 2026*