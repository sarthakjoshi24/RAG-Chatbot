import json
import time
import os
import pandas as pd
from typing import Dict, Any, Optional
from dotenv import load_dotenv
from evaluation import load_evaluation_dataset
from rag_graph import create_graph
from langchain_core.messages import HumanMessage

load_dotenv()

# Default maximum number of *new* evaluation questions per corpus when running
# interactive evaluations (can be overridden via env var).
DEFAULT_MAX_EVAL_QUESTIONS = int(os.getenv("MAX_EVAL_QUESTIONS", "30"))


def run_batch_evaluation(corpus_name: str, max_questions: Optional[int] = None) -> pd.DataFrame:
    """
    Run RAG pipeline across multiple corpora and compute evaluation metrics.
    
    Args:
        corpus_name: Name of the corpus to evaluate (e.g., "corpus_50", "corpus_150")
        
    Returns:
        pd.DataFrame: Evaluation results with all metrics
    """
    print(f"Starting batch evaluation for {corpus_name}...")

    # Paths for per-corpus results
    results_dir = "results"
    os.makedirs(results_dir, exist_ok=True)
    csv_path = os.path.join(results_dir, f"{corpus_name}_evaluation.csv")

    # Load any existing results so we can skip already-evaluated questions
    existing_results_df: Optional[pd.DataFrame] = None
    completed_ids = set()
    if os.path.exists(csv_path):
        try:
            existing_results_df = pd.read_csv(csv_path)
            if "question_id" in existing_results_df.columns:
                completed_ids = set(existing_results_df["question_id"].tolist())
            print(f"Found {len(completed_ids)} previously evaluated questions for {corpus_name}.")
        except Exception as e:
            print(f"Warning: could not read existing results for {corpus_name}: {e}")
            existing_results_df = None
            completed_ids = set()

    # Load evaluation dataset
    try:
        questions = load_evaluation_dataset()
        print(f"Loaded {len(questions)} evaluation questions")
    except Exception as e:
        print(f"Error loading evaluation dataset: {e}")
        return pd.DataFrame()
    
    # Initialize RAG graph
    try:
        graph = create_graph()
        print("RAG graph initialized successfully")
    except Exception as e:
        print(f"Error initializing RAG graph: {e}")
        return pd.DataFrame()
    
    # Start results with any existing rows so stats are over all completed questions
    results: list[Dict[str, Any]] = []
    if existing_results_df is not None and not existing_results_df.empty:
        results.extend(existing_results_df.to_dict(orient="records"))

    # Determine which questions still need evaluation
    remaining_questions = [q for q in questions if q["id"] not in completed_ids]
    if max_questions is not None and max_questions > 0:
        remaining_questions = remaining_questions[:max_questions]

    print(f"{len(remaining_questions)} questions remaining to evaluate for {corpus_name}.")

    # Process each remaining query
    for i, question in enumerate(remaining_questions):
        query = question['query']
        ground_truth = question['ground_truth']
        question_id = question['id']
        
        print(f"Processing question {question_id}: {query[:50]}...")
        
        try:
            # Measure latency
            start_time = time.time()
            
            # Run RAG pipeline
            config = {"configurable": {"thread_id": f"eval_{question_id}"}}
            events = graph.stream(
                {
                    "messages": [HumanMessage(content=query)],
                    "corpus_name": corpus_name,
                    "query": query,
                    "evaluation_mode": True,
                    "ground_truth": ground_truth
                }, 
                config, 
                stream_mode="values"
            )
            
            # Extract results
            retrieved_context = ""
            generated_answer = ""
            metrics = {}
            
            for event in events:
                if "context" in event:
                    retrieved_context = event["context"]
                if "messages" in event:
                    messages = event["messages"]
                    if messages:
                        last_msg = messages[-1]
                        if hasattr(last_msg, 'content'):
                            generated_answer = last_msg.content
                if "metrics" in event:
                    metrics = event["metrics"]
            
            latency = time.time() - start_time
            
            # Store result
            result = {
                'question_id': question_id,
                'query': query,
                'ground_truth': ground_truth,
                'retrieved_context': retrieved_context,
                'generated_answer': generated_answer,
                'latency_seconds': latency,
                **metrics
            }
            
            results.append(result)
            print(f"  ✓ Question {question_id} completed in {latency:.2f}s")
            
        except Exception as e:
            print(f"  ✗ Error processing question {question_id}: {e}")
            
            # If it's a thread pool shutdown error, try once more with fresh client
            if "cannot schedule new futures" in str(e):
                print(f"  🔄 Retrying question {question_id} with fresh client...")
                try:
                    # Reinitialize graph to get fresh clients
                    fresh_graph = create_graph()
                    fresh_config = {"configurable": {"thread_id": f"eval_retry_{question_id}"}}
                    
                    # Retry the evaluation
                    fresh_events = fresh_graph.stream(
                        {
                            "messages": [HumanMessage(content=query)],
                            "corpus_name": corpus_name,
                            "query": query,
                            "evaluation_mode": True,
                            "ground_truth": ground_truth
                        }, 
                        fresh_config, 
                        stream_mode="values"
                    )
                    
                    # Extract results from retry
                    fresh_retrieved_context = ""
                    fresh_generated_answer = ""
                    fresh_metrics = {}
                    
                    for event in fresh_events:
                        if "context" in event:
                            fresh_retrieved_context = event["context"]
                        if "messages" in event:
                            messages = event["messages"]
                            if messages:
                                last_msg = messages[-1]
                                if hasattr(last_msg, 'content'):
                                    fresh_generated_answer = last_msg.content
                        if "metrics" in event:
                            fresh_metrics = event["metrics"]
                    
                    # Store successful retry result
                    retry_result = {
                        'question_id': question_id,
                        'query': query,
                        'ground_truth': ground_truth,
                        'retrieved_context': fresh_retrieved_context,
                        'generated_answer': fresh_generated_answer,
                        'latency_seconds': 0,  # Skip latency for retry
                        **fresh_metrics
                    }
                    
                    results.append(retry_result)
                    print(f"  ✓ Question {question_id} completed on retry")
                    continue
                    
                except Exception as retry_e:
                    print(f"  ✗ Retry failed for question {question_id}: {retry_e}")
            
            # Store partial result with error
            error_result = {
                'question_id': question_id,
                'query': query,
                'ground_truth': ground_truth,
                'retrieved_context': "",
                'generated_answer': "",
                'latency_seconds': 0,
                'answer_correctness': None,
                'context_recall': None,
                'answer_similarity': None,
                'context_relevancy': None,
                'faithfulness': None,
                'answer_relevancy': None,
                'error': str(e)
            }
            results.append(error_result)
            continue
    
    # Convert to DataFrame
    df = pd.DataFrame(results)
    
    # Save CSV (append/update existing file path defined earlier)
    try:
        df.to_csv(csv_path, index=False)
        print(f"Results saved to {csv_path}")
    except Exception as e:
        print(f"Error saving CSV: {e}")
    
    # Print summary statistics
    print(f"\nEvaluation Summary for {corpus_name}:")
    print(f"Total questions: {len(questions)}")
    print(f"Successfully processed: {len([r for r in results if 'error' not in r])}")
    print(f"Failed: {len([r for r in results if 'error' in r])}")
    
    # Metric statistics (excluding None values)
    for metric in ['answer_correctness', 'context_recall', 'answer_similarity', 
                  'context_relevancy', 'faithfulness', 'answer_relevancy']:
        valid_scores = [r[metric] for r in results if r.get(metric) is not None]
        if valid_scores:
            print(f"{metric}: mean={sum(valid_scores)/len(valid_scores):.3f}, "
                  f"min={min(valid_scores):.3f}, max={max(valid_scores):.3f}")
    
    return df

def run_full_experiment():
    """
    Evaluate corpus_50 and generate summary results.
    
    Evaluates: corpus_50 only
    """
    corpora = ["corpus_50"]
    all_results = []
    
    print("Starting full RAG evaluation experiment...")
    print("=" * 60)
    
    for corpus in corpora:
        print(f"\nEvaluating {corpus}...")
        print("-" * 40)
        
        # Run batch evaluation for this corpus
        results_df = run_batch_evaluation(corpus)
        
        if results_df.empty:
            print(f"Failed to evaluate {corpus}")
            continue
        
        # Compute mean metrics for this corpus
        summary_row = {
            'corpus': corpus,
            'answer_correctness': results_df['answer_correctness'].mean(),
            'context_recall': results_df['context_recall'].mean(),
            'answer_similarity': results_df['answer_similarity'].mean(),
            'context_relevancy': results_df['context_relevancy'].mean(),
            'faithfulness': results_df['faithfulness'].mean(),
            'answer_relevancy': results_df['answer_relevancy'].mean(),
            'avg_latency': results_df['latency_seconds'].mean()
        }
        
        # Print corpus summary
        print(f"\nSummary for {corpus}:")
        print(f"  Answer Correctness: {summary_row['answer_correctness']:.3f}")
        print(f"  Context Recall: {summary_row['context_recall']:.3f}")
        print(f"  Answer Similarity: {summary_row['answer_similarity']:.3f}")
        print(f"  Context Relevancy: {summary_row['context_relevancy']:.3f}")
        print(f"  Faithfulness: {summary_row['faithfulness']:.3f}")
        print(f"  Answer Relevancy: {summary_row['answer_relevancy']:.3f}")
        print(f"  Avg Latency: {summary_row['avg_latency']:.2f}s")
        
        all_results.append(summary_row)
    
    # Create summary DataFrame
    summary_df = pd.DataFrame(all_results)
    
    # Save summary results
    results_dir = "results"
    os.makedirs(results_dir, exist_ok=True)
    summary_path = os.path.join(results_dir, "summary_results.csv")
    
    try:
        summary_df.to_csv(summary_path, index=False)
        print(f"\n✓ Summary results saved to {summary_path}")
    except Exception as e:
        print(f"Error saving summary CSV: {e}")
    
    # Print final summary
    print("\n" + "=" * 60)
    print("EXPERIMENT SUMMARY")
    print("=" * 60)
    print(summary_df.to_string(index=False, float_format='%.3f'))

    return summary_df

if __name__ == "__main__":
    # Run full experiment for corpus_50
    summary_df = run_full_experiment()
    print(f"\nFull experiment completed. Summary shape: {summary_df.shape}")
