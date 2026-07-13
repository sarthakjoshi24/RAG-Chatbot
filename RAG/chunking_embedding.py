import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter, MarkdownHeaderTextSplitter
from pathlib import Path

load_dotenv()

CORPORA_BASE_PATH = os.getenv("CORPORA_BASE_PATH", "./data/corpora")
DB_PATH = os.getenv("DB_PATH", "./chroma_db_mxbai")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "mxbai-embed-large")  # mxbai-embed-large outperforms nomic-embed-text on MTEB benchmark
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
DEFAULT_CORPUS = os.getenv("DEFAULT_CORPUS", "corpus_50")

def initialize_vector_store(corpus_name=None):
    """
    Scans the corpus folder, chunks the files, and creates a local vector store.
    
    Args:
        corpus_name: Name of the corpus to use (e.g., "corpus_50", "corpus_150")
                    If None, uses DEFAULT_CORPUS
    
    Returns:
        Tuple[Chroma, List[Document]]: Vector store and all documents for BM25
    """
    if corpus_name is None:
        corpus_name = DEFAULT_CORPUS
    
    corpus_path = Path(CORPORA_BASE_PATH) / corpus_name
    
    if not corpus_path.exists():
        print(f"Corpus path {corpus_path} does not exist!")
        return None, None

    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL, base_url=OLLAMA_BASE_URL)
    
    # Create corpus-specific DB path
    corpus_db_path = f"{DB_PATH}_{corpus_name}"
    
    # If the DB already has data, load it directly
    if os.path.exists(corpus_db_path) and os.listdir(corpus_db_path):
        print(f"Loading existing vector store from {corpus_db_path}")
        vectorstore = Chroma(persist_directory=corpus_db_path, embedding_function=embeddings)
        # For existing DB, we need to reload documents to create BM25 retriever
        documents = []
        for file_path in corpus_path.iterdir():
            if file_path.is_file() and file_path.suffix.lower() in ['.md', '.txt', '.rst', '.adoc']:
                try:
                    loader = TextLoader(str(file_path), encoding='utf-8')
                    docs = loader.load()
                    for doc in docs:
                        doc.metadata['source_file'] = file_path.name
                        doc.metadata['corpus'] = corpus_name
                    documents.extend(docs)
                except Exception as e:
                    print(f"Error loading {file_path}: {e}")
        
        # Re-chunk for BM25 consistency
        all_splits = []
        for doc in documents:
            if doc.metadata.get('source_file', '').endswith('.md'):
                try:
                    markdown_splitter = MarkdownHeaderTextSplitter(
                        headers_to_split_on=[("#", "H1"), ("##", "H2"), ("###", "H3")]
                    )
                    md_header_splits = markdown_splitter.split_text(doc.page_content)
                    text_splitter = RecursiveCharacterTextSplitter(
                        chunk_size=1500, chunk_overlap=300,
                        separators=["\n\n", "\n", ".", " "]
                    )
                    splits = text_splitter.split_documents(md_header_splits)
                    all_splits.extend(splits)
                except Exception as e:
                    text_splitter = RecursiveCharacterTextSplitter(
                        chunk_size=1500, chunk_overlap=300,
                        separators=["\n\n", "\n", ".", " "]
                    )
                    splits = text_splitter.split_documents([doc])
                    all_splits.extend(splits)
            else:
                text_splitter = RecursiveCharacterTextSplitter(
                    chunk_size=1500, chunk_overlap=300,
                    separators=["\n\n", "\n", ".", " "]
                )
                splits = text_splitter.split_documents([doc])
                all_splits.extend(splits)
        
        return vectorstore, all_splits

    documents = []
    
    # Load all supported document files from corpus
    supported_extensions = ['.md', '.txt', '.rst', '.adoc']
    
    for file_path in corpus_path.iterdir():
        if file_path.is_file() and file_path.suffix.lower() in supported_extensions:
            try:
                loader = TextLoader(str(file_path), encoding='utf-8')
                docs = loader.load()
                # Add metadata about the source
                for doc in docs:
                    doc.metadata['source_file'] = file_path.name
                    doc.metadata['corpus'] = corpus_name
                documents.extend(docs)
                print(f"Loaded {file_path.name}")
            except Exception as e:
                print(f"Error loading {file_path}: {e}")

    if not documents:
        print(f"No documents found in {corpus_path}")
        return None, None

    print(f"Processing {len(documents)} document chunks from {corpus_name}")

    # Split text with improved strategy
    all_splits = []
    
    for doc in documents:
        # For .md files, use MarkdownHeaderTextSplitter first
        if doc.metadata.get('source_file', '').endswith('.md'):
            try:
                markdown_splitter = MarkdownHeaderTextSplitter(
                    headers_to_split_on=[("#", "H1"), ("##", "H2"), ("###", "H3")]
                )
                md_header_splits = markdown_splitter.split_text(doc.page_content)
                
                # Apply RecursiveCharacterTextSplitter as fallback for large chunks
                text_splitter = RecursiveCharacterTextSplitter(
                    chunk_size=1500,
                    chunk_overlap=300,
                    separators=["\n\n", "\n", ".", " "]
                )
                splits = text_splitter.split_documents(md_header_splits)
                all_splits.extend(splits)
            except Exception as e:
                print(f"Markdown splitting failed for {doc.metadata['source_file']}: {e}, falling back to regular splitting")
                # Fallback to regular splitting
                text_splitter = RecursiveCharacterTextSplitter(
                    chunk_size=1500,
                    chunk_overlap=300,
                    separators=["\n\n", "\n", ".", " "]
                )
                splits = text_splitter.split_documents([doc])
                all_splits.extend(splits)
        else:
            # For non-md files, use regular splitting with updated params
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=1500,
                chunk_overlap=300,
                separators=["\n\n", "\n", ".", " "]
            )
            splits = text_splitter.split_documents([doc])
            all_splits.extend(splits)

    # Create Vector Store
    print(f"Creating vector store at {corpus_db_path}")
    vectorstore = Chroma.from_documents(
        documents=all_splits, 
        embedding=embeddings, 
        persist_directory=corpus_db_path
    )
    print(f"Vector store created with {len(all_splits)} chunks")
    return vectorstore, all_splits

def get_available_corpora():
    """
    Returns a list of available corpus folders.
    """
    corpora_path = Path(CORPORA_BASE_PATH)
    if not corpora_path.exists():
        return []
    
    corpora = []
    for item in corpora_path.iterdir():
        if item.is_dir() and item.name.startswith('corpus_'):
            corpora.append(item.name)
    
    return sorted(corpora)
