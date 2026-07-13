import os
from typing import Annotated, Literal, TypedDict, Optional, Dict
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langgraph.graph import END, StateGraph, START
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph.message import add_messages
from chunking_embedding import initialize_vector_store
from llm_judge import evaluate_all_metrics
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever

load_dotenv()

LLM_MODEL = os.getenv("LLM_MODEL", "llama3.1")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    context: Optional[str]
    query: str  # rewriting
    corpus_name: str  # which corpus to use
    ground_truth: Optional[str]
    metrics: Optional[Dict]
    evaluation_mode: bool

def retrieve(state: AgentState):
    """
    Retrieve relevant documents using hybrid search (BM25 + vector MMR).
    K=5 MMR retrieval - change K=1 for degradation experiments
    """
    corpus_name = state.get("corpus_name", "corpus_50")
    vectorstore, all_docs = initialize_vector_store(corpus_name)
    if not vectorstore or not all_docs:
        return {"context": "No documents found."}
    
    search_query = state.get("query", state["messages"][-1].content)

    # Create BM25 retriever
    bm25_retriever = BM25Retriever.from_documents(all_docs, k=5)
    
    # Create vector MMR retriever
    vector_retriever = vectorstore.as_retriever(
        search_kwargs={
            "k": 5,
            "search_type": "mmr",
            "fetch_k": 20,
            "lambda_mult": 0.7
        }
    )
    
    # Combine using EnsembleRetriever (0.4 BM25, 0.6 vector)
    ensemble_retriever = EnsembleRetriever(
        retrievers=[bm25_retriever, vector_retriever],
        weights=[0.4, 0.6]
    )
    
    docs = ensemble_retriever.invoke(search_query)
    
    # Combine content
    context = "\n\n".join([doc.page_content for doc in docs])
    return {"context": context, "evaluation_mode": state.get("evaluation_mode", False)}

def generate(state: AgentState):
    """
    Generate an answer using the retrieved context.
    """
    context = state.get("context", "")
    messages = state["messages"]
    
    # Improved RAG Prompt Template
    template = """You are a helpful assistant. Answer the question using ONLY the context 
below. If the answer is not found in the context, respond with exactly: 
"I don't have enough information to answer this question."

Context:
{context}

Question: {question}

Answer (mention the source file name when possible):"""
    prompt = ChatPromptTemplate.from_template(template)
    llm = ChatOllama(model=LLM_MODEL, temperature=0, base_url=OLLAMA_BASE_URL)
    
    chain = prompt | llm
    
    response = chain.invoke({
        "context": context,
        "question": messages[-1].content
    })
    
    return {"messages": [response], "evaluation_mode": state.get("evaluation_mode", False)}

def contextualize_query(state: AgentState):
    """
    If there is history, rewrite the latest question to be standalone.
    FIX: First message now correctly sets query instead of returning empty,
         which was causing empty query in evaluate node.
    """
    messages = state["messages"]
    last_message = messages[-1]
    print(messages)
    
    # FIX 2: Set query directly for first message instead of returning empty
    # Previous code returned {"messages": []} which left state["query"] unset,
    # causing evaluate node to run with empty query string
    if len(messages) <= 1:
        return {"query": last_message.content}

    # Prompt to rewrite the query for multi-turn conversations
    system_prompt = """Given a chat history and the latest user question \
    which might reference context in the chat history, formulate a standalone question \
    which can be understood without the chat history. Do NOT answer the question, \
    just rewrite it if needed and otherwise return it as is."""
    
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            ("placeholder", "{chat_history}"),
            ("human", "{question}"),
        ]
    )
    
    llm = ChatOllama(model=LLM_MODEL, temperature=0, base_url=OLLAMA_BASE_URL)
    chain = prompt | llm | StrOutputParser()
    
    # Extract history (excluding the last new message)
    history = messages[:-1]
    
    rewritten_query = chain.invoke({
        "chat_history": history,
        "question": last_message.content
    })
    
    return {"query": rewritten_query, "evaluation_mode": state.get("evaluation_mode", False)}

def evaluate(state: AgentState):
    """
    Run LLM-as-Judge evaluation using llama-maverick.
    """
    # 1. If evaluation_mode is False, return state unchanged
    if not state.get("evaluation_mode", False):
        return {}
    
    # 2. Extract required fields
    query = state.get("query", "")
    ground_truth = state.get("ground_truth", "")
    context = state.get("context", "")
    
    # Extract generated answer (last AI message from state["messages"])
    generated_answer = ""
    messages = state.get("messages", [])
    for message in reversed(messages):
        if isinstance(message, AIMessage):
            generated_answer = message.content
            break
    
    # 3. Call combined metric function from llm_judge.py
    metrics = evaluate_all_metrics(
        query=query,
        context=context,
        answer=generated_answer,
        ground_truth=ground_truth,
    )
    
    # 4. Store results in state
    return {"metrics": metrics}

def should_evaluate(state: AgentState) -> Literal["evaluate", "__end__"]:
    """
    Conditional routing function after generate node.
    """
    return "evaluate" if state.get("evaluation_mode", False) else "__end__"

def create_graph():
    builder = StateGraph(AgentState)
    builder.add_node("contextualize_query", contextualize_query)
    builder.add_node("retrieve", retrieve)
    builder.add_node("generate", generate)
    builder.add_node("evaluate", evaluate)
    
    builder.add_edge(START, "contextualize_query")
    builder.add_edge("contextualize_query", "retrieve")
    builder.add_edge("retrieve", "generate")
    builder.add_conditional_edges(
        "generate",
        should_evaluate,
        {
            "evaluate": "evaluate",
            "__end__": END
        }
    )
    builder.add_edge("evaluate", END)
    
    memory = MemorySaver()
    graph = builder.compile(checkpointer=memory)
    return graph