import json
from typing import List, Dict
from pathlib import Path


def load_evaluation_dataset() -> List[Dict]:
    """
    Load evaluation questions with ground truth answers from questions_100.json.
    
    Returns:
        List[Dict]: List of evaluation questions sorted by id for deterministic ordering
    """
    questions_file = Path("questions.json")
    
    if not questions_file.exists():
        raise FileNotFoundError(
            f"questions.json not found at {questions_file.absolute()}"
        )
    
    with open(questions_file, 'r', encoding='utf-8') as f:
        questions = json.load(f)
    
    # Sort by id for deterministic ordering
    sorted_questions = sorted(questions, key=lambda x: x['id'])
    
    return sorted_questions


def main():
    """
    Entry point when running this script directly.
    """
    try:
        dataset = load_evaluation_dataset()
        
        print(f"\nLoaded {len(dataset)} questions:\n")
        print(json.dumps(dataset, indent=2))
        
    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    main()