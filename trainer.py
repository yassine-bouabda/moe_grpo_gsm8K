"""
Training pipeline for GRPO (Group Relative Policy Optimization).
"""

import gc
import torch
import logging
from trl import GRPOConfig, GRPOTrainer
from transformers import set_seed, TrainerCallback

from config import TrainingConfig
from model_manager import ModelManager
from data_processor import GSM8KDataProcessor
from utils import check_answer, check_numbers, match_format_exactly, match_format_approximately, log_trainable_parameters

import wandb
WANDB_AVAILABLE = True


logger = logging.getLogger(__name__)


class ExpertMonitoringCallback(TrainerCallback):
    """Callback to monitor expert utilization during training."""
    
    def __init__(self, expert_monitor):
        self.expert_monitor = expert_monitor
    
    def on_log(self, args, state, control, logs=None, **kwargs):
        """Log expert metrics during training."""
        if logs is not None:
            expert_metrics = self.expert_monitor.get_expert_metrics()
            if expert_metrics:
                # Add expert metrics to logs
                for key, value in expert_metrics.items():
                    logs[f"experts/{key}"] = value
                
                # Log directly to wandb to guarantee persistence
                if WANDB_AVAILABLE and wandb.run is not None:
                    wandb.log(
                {f"experts/{k}": float(v) for k, v in expert_metrics.items()},
                commit=True,  # force flush each call
            )
                
                # Console logging for key metrics
                entropy = expert_metrics.get('routing_entropy', 0)
                std = expert_metrics.get('expert_usage_std', 0)
                ratio = expert_metrics.get('expert_usage_ratio', 0)
                calls = expert_metrics.get('total_routing_calls', 0)
                
                logger.info(f"Expert Utilization - Entropy: {entropy:.3f}, Std: {std:.3f}, Ratio: {ratio:.2f}, Calls: {calls}")




class GRPOTrainingPipeline:
    """Main training pipeline for GRPO."""
    
    def __init__(self, config: TrainingConfig):
        self.config = config
        set_seed(config.seed)
        
        # Initialize wandb if requested and available
        if config.use_wandb and WANDB_AVAILABLE:
            self._init_wandb()
        elif config.use_wandb and not WANDB_AVAILABLE:
            logger.warning("wandb requested but not installed. Install with: pip install wandb")
            self.config.use_wandb = False
        
        # Initialize components
        self.model_manager = ModelManager(config)
        self.model, self.tokenizer = self.model_manager.setup_model_and_tokenizer()

        # ------------------------------------------------------------------
        # Debug helper: print parameter statistics BEFORE any training begins
        # ------------------------------------------------------------------
        log_trainable_parameters(self.model)
        
        self.data_processor = GSM8KDataProcessor(self.tokenizer)
        self.train_dataset = self.data_processor.load_and_prepare_dataset()
        
    
    def _init_wandb(self):
        """Initialize Weights & Biases tracking."""
        wandb_config = {
            # Model config
            "model_name": self.config.model_name,
            "lora_r": self.config.lora_r,
            "lora_alpha": self.config.lora_alpha,
            "lora_dropout": self.config.lora_dropout,
            
            # Training hyperparameters
            "learning_rate": self.config.learning_rate,
            "batch_size": self.config.batch_size,
            "gradient_accumulation_steps": self.config.gradient_accumulation_steps,
            "num_generations": self.config.num_generations,
            "max_steps": self.config.max_steps,
            "num_train_epochs": self.config.num_train_epochs,
            
            # Generation parameters
            "max_prompt_length": self.config.max_prompt_length,
            "max_completion_length": self.config.max_completion_length,
            "temperature": self.config.temperature,
            "top_p": self.config.top_p,
            
            # System
            "seed": self.config.seed,
            "use_bf16": self.config.use_bf16,
        }
        
        wandb.init(
            project=self.config.wandb_project,
            name=self.config.wandb_run_name,
            entity=self.config.wandb_entity,
            config=wandb_config,
            tags=["grpo", "gsm8k", "math-reasoning"]
        )
        
        logger.info(f"Initialized wandb tracking: {wandb.run.url}")
        
    def create_grpo_config(self):
        """Create GRPO training configuration."""
        return GRPOConfig(
            output_dir=self.config.output_dir,
            learning_rate=self.config.learning_rate,
            per_device_train_batch_size=self.config.batch_size,
            gradient_accumulation_steps=self.config.gradient_accumulation_steps,
            num_train_epochs=self.config.num_train_epochs,
            max_steps=self.config.max_steps,
            
            # GRPO specific
            num_generations=self.config.num_generations,
            max_prompt_length=self.config.max_prompt_length,
            max_completion_length=self.config.max_completion_length,
            temperature=self.config.temperature,
            top_p=self.config.top_p,
            
            # Simple optimization settings
            max_grad_norm=1.0,  # Allow larger gradients for LoRA layers
            
            # Logging
            logging_steps=self.config.logging_steps,
            save_steps=self.config.save_steps,
            report_to=["tensorboard", "wandb"] if self.config.use_wandb else ["tensorboard"],
            
            # Memory efficiency
            gradient_checkpointing=True,
            bf16=self.config.use_bf16,
        )
    
    def train(self):
        """Run the training loop."""
        logger.info("Starting GRPO training...")
        
        # Create trainer
        grpo_config = self.create_grpo_config()
        
        trainer = GRPOTrainer(
            model=self.model,
            processing_class=self.tokenizer,
            reward_funcs=[check_answer, check_numbers, match_format_exactly, match_format_approximately],
            args=grpo_config,
            train_dataset=self.train_dataset,
            peft_config=self.model_manager.peft_config,
        )
        
        # Add expert monitoring callback
        expert_callback = ExpertMonitoringCallback(self.model_manager.expert_monitor)
        trainer.add_callback(expert_callback)

        # Train
        train_output = trainer.train()
        
        # Save final model
        logger.info(f"Saving model to {self.config.output_dir}/final_model")
        trainer.save_model(f"{self.config.output_dir}/final_model")
        
        return train_output
    
    def evaluate_sample(self, num_samples: int = 5):
        """Generate and evaluate sample outputs."""
        logger.info("Generating sample outputs...")
        
        self.model.eval()
        samples = self.train_dataset.select(range(min(num_samples, len(self.train_dataset))))

        results = []
        with torch.no_grad():
            for sample in samples:
                # ----------------------------------------------------------
                # 1. Build chat prompt → plain text input for the tokenizer  
                # ----------------------------------------------------------
                chat_prompt = sample["prompt"]  # List[Dict[str,str]] (system+user)

                # HF >= 4.38 provides a convenient helper.  We fall back to a
                # naive concat if it does not exist (older versions).
                if hasattr(self.tokenizer, "apply_chat_template"):
                    prompt_text = self.tokenizer.apply_chat_template(
                        chat_prompt,
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                else:
                    # Fallback: simple "<role>: <content>" join.
                    prompt_text = "\n".join([
                        f"{m['role']}: {m['content']}" for m in chat_prompt
                    ]) + "\nassistant: "

                inputs = self.tokenizer(
                    prompt_text,
                    return_tensors="pt",
                    truncation=True,
                    max_length=self.config.max_prompt_length,
                ).to(self.model.device)

                # ----------------------------------------------------------
                # 2. Generation
                # ----------------------------------------------------------
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=self.config.max_completion_length,
                    temperature=self.config.temperature,
                    top_p=self.config.top_p,
                    do_sample=True,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                )

                # Strip the prompt portion to obtain only the assistant reply
                generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
                completion_text = generated_text[len(prompt_text):]

                # Wrap completion in chat format expected by reward helpers
                completion_msg = [{"role": "assistant", "content": completion_text}]

                # ----------------------------------------------------------
                # 3. Reward computation (all helpers return list[float])
                # ----------------------------------------------------------
                prompt_wrapper = [chat_prompt]
                completion_wrapper = [completion_msg]
                answers = [sample["answer"]]

                reward_answer   = check_answer(prompt_wrapper, completion_wrapper, answers)[0]
                reward_numbers  = check_numbers(prompt_wrapper, completion_wrapper, answers)[0]
                reward_fmt_exact = match_format_exactly(completion_wrapper)[0]
                reward_fmt_approx = match_format_approximately(completion_wrapper)[0]

                total_reward = (
                    reward_answer +
                    reward_numbers +
                    reward_fmt_exact +
                    reward_fmt_approx
                )

                results.append({
                    "prompt": prompt_text[:100] + "...",
                    "completion": completion_text[:200] + "...",
                    "ground_truth": sample.get("answer"),
                    "reward": total_reward,
                })

                logger.info(
                    f"Sample {len(results)} – Reward: {total_reward:.2f} | "
                    f"Ans:{reward_answer:.2f} Num:{reward_numbers:.2f} "
                    f"FmtE:{reward_fmt_exact:.2f} FmtA:{reward_fmt_approx:.2f}"
                )
         
        # Log sample results to wandb
        if self.config.use_wandb and WANDB_AVAILABLE:
            avg_reward = sum(r['reward'] for r in results) / len(results)
            log_data = {
                "eval/avg_reward": avg_reward,
                "eval/num_samples": len(results)
            }
            
            # Add expert utilization metrics
            expert_metrics = self.model_manager.expert_monitor.get_expert_metrics()
            if expert_metrics:
                for key, value in expert_metrics.items():
                    if key != 'expert_usage_mean':  # Skip the list
                        log_data[f"experts/{key}"] = value
            
            wandb.log(log_data)
        
        return results
    
    def cleanup(self):
        """Clean up resources."""
        # Finish wandb run if active
        if self.config.use_wandb and WANDB_AVAILABLE:
            try:
                wandb.finish()
            except Exception as e:
                logger.warning(f"Error finishing wandb run: {e}")
        
        # Clean up expert monitoring hooks
        self.model_manager.expert_monitor.cleanup()
        
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


