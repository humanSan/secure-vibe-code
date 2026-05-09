import torch
from datasets import load_dataset
from unsloth import FastLanguageModel, PatchDPOTrainer
from unsloth import get_chat_template
from trl import DPOTrainer, DPOConfig

def main():

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    if torch.cuda.is_available():
        print(f"GPU Name: {torch.cuda.get_device_name(0)}")

    PatchDPOTrainer()
    
    max_seq_length = 4096
    
    print("Loading model and tokenizer...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name="unsloth/gemma-4-E4B-it",
        max_seq_length=max_seq_length,
        dtype=None,          # Auto-detects bf16/fp16
        load_in_4bit=False,  # Set to False for LoRA (16-bit)
    )
    
    print("Adding LoRA adapters...")
    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        lora_alpha=16,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=3407,
    )
    
    print("Configuring chat template...")
    tokenizer = get_chat_template(
        tokenizer,
        chat_template="gemma-4", # Non-thinking template as requested
    )
    
    print("Loading and formatting dataset...")
    # Optional: Set this to a list of specific languages (e.g., ["Python", "Java"]) to filter the dataset.
    # Set to None or an empty list to train on the entire dataset.
    TARGET_LANGUAGES = ["python", "javascript", "c++", "go"]
    
    # Loading the dataset from Hugging Face
    dataset = load_dataset("CyberNative/Code_Vulnerability_Security_DPO", split="train")
    
    if TARGET_LANGUAGES:
        target_langs_lower = [lang.lower() for lang in TARGET_LANGUAGES]
        print(f"Filtering dataset to only include {TARGET_LANGUAGES} samples...")
        dataset = dataset.filter(lambda x: x.get("lang", "").lower() in target_langs_lower)
        print(f"Filtered dataset size: {len(dataset)} samples")
    
    def format_dpo(sample):
        system = sample.get('system', '')
        question = sample.get('question', '')
        chosen = sample.get('chosen', '')
        rejected = sample.get('rejected', '')
    
        messages = []
        if system and system.strip():
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": question})
        
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        
        return {
            "prompt": prompt,
            "chosen": chosen + tokenizer.eos_token,
            "rejected": rejected + tokenizer.eos_token,
            "images": None,
        }
    
    dataset = dataset.map(format_dpo)
    
    print("Initializing DPOTrainer...")
    
    # Bypass Unsloth's vision model check so it treats the dataset as text-only
    original_model_type = getattr(model.config, "model_type", None)
    if original_model_type:
        model.config.model_type = "llama"

    dpo_trainer = DPOTrainer(
        model=model,
        ref_model=None, # Unsloth automatically handles reference model
        args=DPOConfig(
            per_device_train_batch_size=1,
            gradient_accumulation_steps=4,  #
            warmup_ratio=0.1,
            # max_steps=10, # 100 steps for fine-tuning. Can adjust to num_train_epochs=1
            num_train_epochs=1,
            learning_rate=5e-5,
            optim="adamw_8bit",
            weight_decay=0.0,
            lr_scheduler_type="linear",
            seed=42,
            output_dir="outputs",
            # overwrite_output_dir=True,
            report_to="none",
            logging_steps=1,  # Show progress
            max_prompt_length=2048,
            max_length=max_seq_length,
            dataset_num_proc=2,  # Parallelize dataset
        ),
        beta=0.1,
        train_dataset=dataset,
        tokenizer=tokenizer.tokenizer if hasattr(tokenizer, "tokenizer") else tokenizer,
    )
    
    if original_model_type:
        model.config.model_type = original_model_type
    
    print("Starting training...")
    dpo_trainer.train()
    
    print("Saving LoRA adapters...")
    model.save_pretrained("gemma4-e4b-secure-lora")
    tokenizer.save_pretrained("gemma4-e4b-secure-lora")
    
    print("Saving merged 16-bit model...")
    model.save_pretrained_merged("gemma4-e4b-secure-merged", tokenizer, save_method="merged_16bit")
    
    print("Saving GGUF model...")
    model.save_pretrained_gguf("gemma4-e4b-secure-gguf", tokenizer, quantization_method="q4_k_m")
    
    print("All tasks completed successfully!")

if __name__ == "__main__":
    main()
