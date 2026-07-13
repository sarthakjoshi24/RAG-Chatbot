import pandas as pd
import matplotlib.pyplot as plt
import os
from pathlib import Path

def load_summary_results():
    """
    Load summary results from CSV file.
    
    Returns:
        pd.DataFrame: Summary results with metrics for all corpora
    """
    summary_path = "results/summary_results.csv"
    
    if not os.path.exists(summary_path):
        raise FileNotFoundError(f"Summary results not found at {summary_path}")
    
    df = pd.read_csv(summary_path)
    return df

def extract_corpus_size(corpus_name):
    """
    Extract numeric size from corpus name (e.g., corpus_150 -> 150).
    """
    return int(corpus_name.split('_')[1])

def create_plots(df):
    """
    For single corpus evaluation, only print summary statistics.
    Plotting functionality is disabled since we only have one data point.
    
    Args:
        df: DataFrame with summary results
    """
    print("Single corpus evaluation detected - skipping plot generation")
    print_summary_statistics(df)

def create_metric_plots(df, metrics, plots_dir, title_prefix):
    """
    Create plots for a group of metrics.
    
    Args:
        df: DataFrame with data
        metrics: List of (column_name, display_name, color) tuples
        plots_dir: Directory to save plots
        title_prefix: Prefix for plot titles
    """
    for metric_col, display_name, color in metrics:
        plt.figure(figsize=(10, 6))
        
        # Plot line with markers
        plt.plot(df['corpus_size'], df[metric_col], 
                marker='o', linewidth=2, markersize=8, 
                color=color, label=display_name)
        
        # Customize plot
        plt.title(f'{title_prefix}: {display_name}', fontsize=14, fontweight='bold')
        plt.xlabel('Corpus Size (number of documents)', fontsize=12)
        plt.ylabel('Score', fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.legend()
        
        # Set y-axis limits
        plt.ylim(0, 1.05)
        
        # Add data labels
        for i, (size, score) in enumerate(zip(df['corpus_size'], df[metric_col])):
            plt.annotate(f'{score:.3f}', (size, score), 
                        textcoords="offset points", xytext=(0,10), ha='center')
        
        # Save plot
        filename = f"{metric_col}.png"
        filepath = os.path.join(plots_dir, filename)
        plt.tight_layout()
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Saved {display_name} plot to {filepath}")


def print_summary_statistics(df):
    """
    Print summary statistics for single corpus evaluation.
    
    Args:
        df: DataFrame with summary results
    """
    print("\n" + "="*60)
    print("RAG EVALUATION SUMMARY - CORPUS_50")
    print("="*60)
    
    if len(df) == 1:
        row = df.iloc[0]
        print(f"\nCorpus {row['corpus']} documents:")
        print(f"  Answer Correctness: {row['answer_correctness']:.3f}")
        print(f"  Context Recall: {row['context_recall']:.3f}")
        print(f"  Answer Similarity: {row['answer_similarity']:.3f}")
        print(f"  Context Relevancy: {row['context_relevancy']:.3f}")
        print(f"  Faithfulness: {row['faithfulness']:.3f}")
        print(f"  Answer Relevancy: {row['answer_relevancy']:.3f}")
    else:
        # Fallback for multiple corpora (shouldn't happen with current setup)
        df_sorted = df.sort_values('corpus_size')
        
        for _, row in df_sorted.iterrows():
            print(f"\nCorpus {row['corpus_size']} documents:")
            print(f"  Answer Correctness: {row['answer_correctness']:.3f}")
            print(f"  Context Recall: {row['context_recall']:.3f}")
            print(f"  Answer Similarity: {row['answer_similarity']:.3f}")
            print(f"  Context Relevancy: {row['context_relevancy']:.3f}")
            print(f"  Faithfulness: {row['faithfulness']:.3f}")
            print(f"  Answer Relevancy: {row['answer_relevancy']:.3f}")
        
        # Calculate degradation if multiple corpora
        if len(df) >= 2:
            smallest = df.iloc[0]
            largest = df.iloc[-1]
            
            print(f"\nDegradation from {smallest['corpus_size']} to {largest['corpus_size']} documents:")
            
            metrics = ['answer_correctness', 'context_recall', 'answer_similarity', 
                      'context_relevancy', 'faithfulness', 'answer_relevancy']
            
            for metric in metrics:
                degradation = smallest[metric] - largest[metric]
                percent_change = (degradation / smallest[metric]) * 100
                print(f"  {metric}: {degradation:+.3f} ({percent_change:+.1f}%)")

def main():
    """
    Main function to load results and display summary for single corpus evaluation.
    """
    try:
        # Load summary results
        df = load_summary_results()
        print(f"Loaded summary results with {len(df)} corpora")
        
        # Display summary (no plotting for single corpus)
        create_plots(df)
        
        print(f"\n✓ Single corpus evaluation completed")
        print("="*60)
        
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Please run the batch evaluation first to generate summary_results.csv")
    except Exception as e:
        print(f"Unexpected error: {e}")

if __name__ == "__main__":
    main()
