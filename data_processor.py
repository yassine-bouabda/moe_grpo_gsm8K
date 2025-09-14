"""
Data processing for GSM8K mathematical reasoning dataset.
"""

import re
import logging
from typing import Dict, List, Tuple
from datasets import load_dataset, Dataset
from transformers import PreTrainedTokenizer
from utils import REASONING_START, REASONING_END, SOLUTION_START, SOLUTION_END

logger = logging.getLogger(__name__)


SYSTEM_PROMPT = \
f"""You are given a problem.
Think about the problem and provide your working out.
Place it between {REASONING_START} and {REASONING_END}.
Then, provide your solution between {SOLUTION_START}{SOLUTION_END}"""

class GSM8KDataProcessor:
    """Handles loading and preprocessing of GSM8K dataset."""
    
    def __init__(self, tokenizer: PreTrainedTokenizer):
        self.tokenizer = tokenizer
    

    def process_sample(self, sample: Dict) -> Dict:
        """
        Process a single GSM8K sample.
        """
        question = sample["question"]
        answer = sample["answer"]
        return {
            "prompt": [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": question}],
        "answer": self._extract_answer(answer)
        }
        
    def load_and_prepare_dataset(self, split: str = "train") -> Dataset:
        """
        Load and prepare the GSM8K dataset for training.
        
        Args:
            split: Dataset split to load ("train" or "test")
            
        Returns:
            Preprocessed dataset
        """
        logger.info(f"Loading GSM8K {split} dataset...")
        
        # Load dataset
        dataset = load_dataset("openai/gsm8k", "main", split =split)
        
        dataset = dataset.map(self.process_sample)
        return dataset 
    
    
    def _extract_answer(self, answer_text: str) -> str | None:
        """
        Extract numerical answer from answer text.
        
        Args:
            answer_text: The answer text containing the solution
            
        Returns:
            Extracted numerical answer or None if not found
        """
        # Look for the last number in the answer
        if "####" not in answer_text: 
            return None
        return answer_text.split("####")[1].strip() 
    
    def test_dataset(self, num_samples: int = 3, split: str = "train"):
        """
        Test the dataset processor by printing a few samples.
        
        Args:
            num_samples: Number of samples to print
            split: Dataset split to use ("train" or "test")
        """
        print(f"Testing GSM8K Dataset Processor - {split} split")
        print("="*60)
        
        # Load a small subset for testing
        dataset = load_dataset("openai/gsm8k", "main", split=split) # type: ignore  
        
        for i in range(min(num_samples, len(dataset))):
            sample = dataset[i]
            processed = self.process_sample(sample)
            
            print(f"\nSAMPLE {i+1}")
            print("-" * 40)
            print("ORIGINAL QUESTION:")
            print(sample["question"])
            print("\nORIGINAL ANSWER:")
            print(sample["answer"])
            print("\nPROCESSED PROMPT:")
            print(processed["prompt"])
            print(f"\nEXTRACTED ANSWER: {processed['answer']}")
            print("="*60)

