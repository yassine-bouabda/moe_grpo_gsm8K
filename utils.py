import re
import logging
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import torch

logger = logging.getLogger(__name__)


## Reward functions Helpers 

REASONING_START = "<thinking>"
REASONING_END   = "<end_thinking>"
SOLUTION_START = "<answer>"
SOLUTION_END = "</answer>"

MATCH_FORMAT_PATTERN = re.compile(
    rf"^[\s]{{0,}}"\
    rf"{REASONING_START}.+?{REASONING_END}.*?"\
    rf"{SOLUTION_START}(.+?){SOLUTION_END}"\
    rf"[\s]{{0,}}$",
    flags = re.MULTILINE | re.DOTALL
)

MATCH_NUMBERS_PATTERN = re.compile(
    rf"{SOLUTION_START}.*?([\d\.]{{1,}})",
    flags = re.MULTILINE | re.DOTALL
)

def match_format_exactly(completions, **kwargs):
    scores = []
    for completion in completions:
        score = 0
        response = completion[0]["content"]
        # Match if format is seen exactly!
        if MATCH_FORMAT_PATTERN.search(response) is not None: score += 3.0
        scores.append(score)
    return scores


def match_format_approximately(completions, **kwargs):
    scores = []
    for completion in completions:
        score = 0
        response = completion[0]["content"]
        # Count how many keywords are seen - we penalize if too many!
        # If we see 1, then plus some points!
        score += 0.5 if response.count(REASONING_START) == 1 else -0.5
        score += 0.5 if response.count(REASONING_END)   == 1 else -0.5
        score += 0.5 if response.count(SOLUTION_START)  == 1 else -0.5
        score += 0.5 if response.count(SOLUTION_END)    == 1 else -0.5
        scores.append(score)
    return scores


def check_answer(prompts, completions, answer, **kwargs):
    question = prompts[0][-1]["content"]
    responses = [completion[0]["content"] for completion in completions]

    extracted_responses = [
        guess.group(1)
        if (guess := MATCH_FORMAT_PATTERN.search(r)) is not None else None \
        for r in responses
    ]

    scores = []
    for guess, true_answer in zip(extracted_responses, answer):
        score = 0
        if guess is None:
            scores.append(0)
            continue
        # Correct answer gets 3 points!
        if guess == true_answer:
            score += 3.0
        # Match if spaces are seen
        elif guess.strip() == true_answer.strip():
            score += 1.5
        else:
            # We also reward it if the answer is close via ratios!
            # Ie if the answer is within some range, reward it!
            try:
                ratio = float(guess) / float(true_answer)
                if   ratio >= 0.9 and ratio <= 1.1: score += 0.5
                elif ratio >= 0.8 and ratio <= 1.2: score += 0.25
                else: score -= 1.0 # Penalize wrong answers
            except:
                score -= 0.5 # Penalize
        scores.append(score)
    return scores


def check_numbers(prompts, completions, answer, **kwargs):
    responses = [completion[0]["content"] for completion in completions]

    extracted_responses = [
        guess.group(1)
        if (guess := MATCH_NUMBERS_PATTERN.search(r)) is not None else None \
        for r in responses
    ]

    scores = []
    for guess, true_answer in zip(extracted_responses, answer):
        if guess is None:
            scores.append(0)
            continue
        # Convert to numbers
        try:
            true_answer = float(true_answer.strip())
            guess       = float(guess.strip())
            scores.append(1.5 if guess == true_answer else 0.0)
        except:
            scores.append(0)
            continue
    return scores


### Debug helpers

def log_trainable_parameters(model):
    """Log how many parameters are trainable vs. frozen for debugging."""
    total_params = 0
    trainable_params = 0
    trainable_names = []
    for n, p in model.named_parameters():
        numel = p.numel()
        total_params += numel
        if p.requires_grad:
            trainable_params += numel
            if len(trainable_names) < 20:
                trainable_names.append(n)

    perc_trainable = 100.0 * trainable_params / total_params if total_params else 0.0
    logger.info("================ PARAMETER DEBUG ================")
    logger.info(f"Total parameters: {total_params / 1e6:.2f} M")
    logger.info(f"Trainable parameters: {trainable_params / 1e6:.2f} M ({perc_trainable:.2f}%)")
    logger.info("Sample trainable parameter names (first 20):")
    for name in trainable_names:
        logger.info(f"  • {name}")
    if trainable_params == 0:
        logger.warning("⚠️  No trainable parameters found! The model appears to be fully frozen.")
    logger.info("===============================================")

## Test helpers
def extract_answer(text: str) -> str:
    """Extract the final answer from <answer> tags."""
    # Look for content inside <answer></answer> tags
    match = re.search(r'<answer>(.*?)</answer>', text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return text.strip()

def generate_answer_interactive(model, tokenizer, question: str, max_new_tokens: int = 200) -> str:
    """Generate answer for a math question with interactive parameters."""
    
    # Format prompt similar to training
    messages = [
        {"role": "system", "content": "You are a helpful math assistant. Think step by step and provide your final answer in <answer></answer> tags."},
        {"role": "user", "content": question}
    ]
    
    # Use chat template if available
    if hasattr(tokenizer, 'apply_chat_template'):
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    else:
        prompt = f"system: {messages[0]['content']}\nuser: {messages[1]['content']}\nassistant:"
    
    # Tokenize and generate
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.7,
            top_p=0.9,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id
        )
    
    # Decode only the new tokens
    response = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
    return response.strip()

print("Helper functions loaded successfully!")

