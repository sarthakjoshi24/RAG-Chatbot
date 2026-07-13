import os
import re
import json
from typing import Optional, Dict
from dotenv import load_dotenv
from langchain_ollama import ChatOllama

load_dotenv()

JUDGE_MODEL = os.getenv("JUDGE_MODEL", "llama-maverick")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

# Initialize the LLM judge
llm_judge = ChatOllama(model=JUDGE_MODEL, temperature=0, base_url=OLLAMA_BASE_URL)

def evaluate_metric(prompt: str) -> Optional[int]:
    """
    Send evaluation prompt to LLM and extract binary score (0 or 1).
    
    Args:
        prompt: Evaluation prompt for the LLM
        
    Returns:
        int: Binary score 0 or 1, or None if parsing fails
    """
    try:
        response = llm_judge.invoke(prompt)
        content = response.content.strip()
        
        # Extract binary value (0 or 1)
        # Look for patterns like "1", "0", "1.0", "0.0", etc.
        match = re.search(r'\b[01]\b', content)
        if match:
            return int(match.group())
        
        # Try to extract from JSON response
        if 'verdict' in content.lower():
            verdict_match = re.search(r'"verdict":\s*([01])', content)
            if verdict_match:
                return int(verdict_match.group())
        
        # Retry once with explicit instruction
        retry_prompt = prompt + "\n\nIMPORTANT: Return only 0 (incorrect/insufficient) or 1 (correct/sufficient)."
        response = llm_judge.invoke(retry_prompt)
        content = response.content.strip()
        
        match = re.search(r'\b[01]\b', content)
        if match:
            return int(match.group())
        
        return None
        
    except Exception:
        return None

# GT-based metrics
def evaluate_answer_correctness(answer: str, ground_truth: str) -> Optional[int]:
    """
    Evaluate if the answer is correct compared to ground truth.
    Returns 1 if correct, 0 if incorrect.
    """
    prompt = f"""You are evaluating whether an answer is correct compared to the ground truth.

<ground_truth>
{ground_truth}
</ground_truth>

<generated_answer>
{answer}
</generated_answer>

**Task:** Determine if the generated answer is factually correct and matches the ground truth.

**Mark as CORRECT (1) if:**
- The answer contains the same key information as ground truth
- The answer is factually accurate
- The answer addresses the same question correctly

**Mark as INCORRECT (0) if:**
- The answer contains major factual errors
- The answer is completely different from ground truth
- The answer does not address the question
- The answer is incomplete or missing key information

Return only 0 (incorrect) or 1 (correct)."""
    
    return evaluate_metric(prompt)

def evaluate_context_recall(context: str, ground_truth: str) -> Optional[int]:
    """
    Evaluate if the context contains information needed to answer the ground truth.
    Returns 1 if sufficient, 0 if insufficient.
    """
    prompt = f"""You are evaluating whether retrieved context contains information needed to answer based on ground truth.

<ground_truth_answer>
{ground_truth}
</ground_truth_answer>

<retrieved_context>
{context}
</retrieved_context>

**Task:** Determine if the context contains sufficient information to construct the ground truth answer.

**Mark as SUFFICIENT (1) if:**
- The context contains all key information needed for the ground truth answer
- The context covers the main points from ground truth
- One could answer using only this context

**Mark as INSUFFICIENT (0) if:**
- The context contains some but not all needed information
- The context provides partial information for the answer
- Additional context would be needed for complete answer
- The context lacks most key information
- The context is not relevant to the ground truth answer

Return only 0 (insufficient) or 1 (sufficient)."""
    
    return evaluate_metric(prompt)

def evaluate_answer_similarity(answer: str, ground_truth: str) -> Optional[int]:
    """
    Evaluate semantic similarity between answer and ground truth.
    Returns 1 if similar, 0 if not similar.
    """
    prompt = f"""You are evaluating semantic similarity between two answers.

<ground_truth>
{ground_truth}
</ground_truth>

<generated_answer>
{answer}
</generated_answer>

**Task:** Determine how semantically similar the generated answer is to the ground truth.

**Mark as SIMILAR (1) if:**
- The answers convey the same meaning
- The answers use similar concepts and information
- The answers are essentially equivalent
- The answers would be considered correct in the same context

**Mark as NOT SIMILAR (0) if:**
- The answers convey different meanings
- The answers are about different topics
- The answers are not equivalent
- The answers would be considered incorrect in the same context

Return only 0 (not similar) or 1 (similar)."""
    
    return evaluate_metric(prompt)

# Non-GT-based metrics
def evaluate_context_relevancy(query: str, context: str) -> Optional[int]:
    """
    Evaluate if retrieved context is relevant to the query.
    Returns 1 if relevant, 0 if not relevant.
    """
    prompt = f"""You are evaluating whether retrieved context is relevant to a query.

<query>
{query}
</query>

<retrieved_context>
{context}
</retrieved_context>

**Task:** Determine if the context is relevant to answering the query.

**Mark as RELEVANT (1) if:**
- The context contains information directly related to the query
- The context can be used to answer the query
- The context addresses the main topic of the query

**Mark as NOT RELEVANT (0) if:**
- The context is unrelated to the query
- The context cannot be used to answer the query
- The context addresses a different topic
- The context is too generic or off-topic

Return only 0 (not relevant) or 1 (relevant)."""
    
    return evaluate_metric(prompt)

def evaluate_faithfulness(context: str, answer: str) -> Optional[int]:
    """
    Evaluate if the answer is faithful to the provided context.
    Returns 1 if faithful, 0 if not faithful.
    """
    prompt = f"""You are evaluating whether an answer is faithful to the provided context.

<context>
{context}
</context>

<answer>
{answer}
</answer>

**Task:** Determine if the answer is faithful to and supported by the context.

**Mark as FAITHFUL (1) if:**
- The answer is fully supported by the context
- The answer does not contain information not present in context
- The answer accurately represents the context information

**Mark as UNFAITHFUL (0) if:**
- The answer contains information not found in context
- The answer contradicts the context
- The answer makes claims not supported by context

**Note:** The answer should not introduce external information beyond the context.

Return only 0 (unfaithful) or 1 (faithful)."""
    
    return evaluate_metric(prompt)

def evaluate_answer_relevancy(query: str, answer: str) -> Optional[int]:
    """
    Evaluate if the answer is relevant to the query.
    Returns 1 if relevant, 0 if not relevant.
    """
    prompt = f"""You are evaluating whether an answer is relevant to the query.

<query>
{query}
</query>

<answer>
{answer}
</answer>

**Task:** Determine if the answer directly addresses and is relevant to the query.

**Mark as RELEVANT (1) if:**
- The answer directly addresses the question asked
- The answer is on-topic and responsive to the query
- The answer provides useful information for the query

**Mark as IRRELEVANT (0) if:**
- The answer does not address the question
- The answer is off-topic or unrelated
- The answer provides no useful information for the query

**Note:** The answer should be responsive to what the user is asking.

Return only 0 (irrelevant) or 1 (relevant)."""
    
    return evaluate_metric(prompt)


def evaluate_all_metrics(
    query: str,
    context: str,
    answer: str,
    ground_truth: str,
) -> Dict[str, Optional[int]]:
    """
    Evaluate all metrics in a single LLM call to improve performance.

    Returns a dict with the same metric keys used elsewhere in the pipeline,
    with each value being 0, 1, or None if parsing fails.
    """
    prompt = f"""You are an automatic evaluator for a Retrieval-Augmented Generation (RAG) system.

You must evaluate the generated answer using several binary metrics.

<query>
{query}
</query>

<context>
{context}
</context>

<ground_truth>
{ground_truth}
</ground_truth>

<answer>
{answer}
</answer>

For each of the following metrics, decide 0 or 1:
- answer_correctness: 1 if the answer is factually correct and matches the ground truth; otherwise 0.
- context_recall: 1 if the context contains sufficient information to construct the ground truth answer; otherwise 0.
- answer_similarity: 1 if the answer is semantically similar to the ground truth; otherwise 0.
- context_relevancy: 1 if the context is relevant to answering the query; otherwise 0.
- faithfulness: 1 if the answer is fully supported by the context and does not hallucinate; otherwise 0.
- answer_relevancy: 1 if the answer is relevant and responsive to the query; otherwise 0.

Return ONLY a single JSON object with this exact schema and integer 0/1 values:
{{
  "answer_correctness": 0 or 1,
  "context_recall": 0 or 1,
  "answer_similarity": 0 or 1,
  "context_relevancy": 0 or 1,
  "faithfulness": 0 or 1,
  "answer_relevancy": 0 or 1
}}"""

    try:
        response = llm_judge.invoke(prompt)
        content = response.content.strip()

        # Try to extract a JSON object from the response
        json_match = re.search(r"\{.*\}", content, re.DOTALL)
        json_str = json_match.group(0) if json_match else content

        data = json.loads(json_str)
    except Exception:
        return {
            "answer_correctness": None,
            "context_recall": None,
            "answer_similarity": None,
            "context_relevancy": None,
            "faithfulness": None,
            "answer_relevancy": None,
        }

    metrics: Dict[str, Optional[int]] = {}
    for key in [
        "answer_correctness",
        "context_recall",
        "answer_similarity",
        "context_relevancy",
        "faithfulness",
        "answer_relevancy",
    ]:
        val = data.get(key)
        if isinstance(val, (int, float)) and int(val) in (0, 1):
            metrics[key] = int(val)
        else:
            metrics[key] = None

    return metrics
