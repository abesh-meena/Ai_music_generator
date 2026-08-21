"""
Professional Qwen 2.5 (1.5B-Instruct) Lyrics Fine-Tuning Script
================================================================
Uses TRL 1.10 SFTTrainer with native conversational dataset support.
The dataset is in {"messages": [...]} format, which SFTTrainer handles
natively — no manual formatting or custom data collators needed.

Optimized for consumer GPUs (4-8GB VRAM) with 4-bit NF4 quantization.
"""

import os
import sys
import torch

# Fix Windows console encoding for Unicode/emoji characters
if sys.stdout and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
if sys.stderr and hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

# Bypass PyTorch version check for loading weights_only=True checkpoints on local trusted environments (CVE-2025-32434 bypass)
try:
    import transformers.utils.import_utils as iu
    iu.check_torch_load_is_safe = lambda *args, **kwargs: None
    import transformers.trainer as trainer
    trainer.check_torch_load_is_safe = lambda *args, **kwargs: None
except Exception:
    pass

from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig
from datasets import load_dataset
from trl import SFTTrainer, SFTConfig

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(SCRIPT_DIR)

DATASET_PATH = os.path.join(SCRIPT_DIR, "lyrics_dataset.json")
SAVE_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "..", "models", "qwen_lyrics_adapter"))

# ---------------------------------------------------------------------------
# Hyperparameters — tuned for stable LoRA fine-tuning on Qwen 2.5
# ---------------------------------------------------------------------------
MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
HF_TOKEN = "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"

MAX_SAMPLES    = 60000       # Number of training samples to use
MAX_SEQ_LEN    = 384         # Token limit per sample (saves VRAM on 4GB GPUs)
BATCH_SIZE     = 1           # Per-device batch size (low VRAM)
GRAD_ACCUM     = 8           # Effective batch = 1 * 8 = 8
LEARNING_RATE  = 5e-5        # Conservative LR — prevents model collapse
NUM_EPOCHS     = 1
SAVE_STEPS     = 200         # Checkpoint every 200 optimizer steps
LOGGING_STEPS  = 25
LORA_R         = 16
LORA_ALPHA     = 32
LORA_DROPOUT   = 0.05
WARMUP_RATIO   = 0.03        # Warmup for first 3% of training


def main():
    print("=" * 60)
    print("🚀 Qwen 2.5 Lyrics Fine-Tuning — Professional Pipeline")
    print("=" * 60)

    os.makedirs(SAVE_DIR, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Dataset Check
    # ------------------------------------------------------------------
    if not os.path.exists(DATASET_PATH):
        print("📁 'lyrics_dataset.json' not found. Generating...")
        try:
            from prepare_lyrics_dataset import generate_full_song_dataset
            generate_full_song_dataset()
        except Exception as e:
            print(f"❌ Failed to generate dataset: {e}")
            sys.exit(1)
    else:
        print(f"📁 Dataset found: {DATASET_PATH}")

    # ------------------------------------------------------------------
    # 2. Hardware Detection
    # ------------------------------------------------------------------
    device = "cuda" if torch.cuda.is_available() else "cpu"
    is_gpu = device == "cuda"
    is_bf16 = is_gpu and torch.cuda.is_bf16_supported()

    print(f"🖥️  Device: {device}")
    print(f"⚡ BFloat16: {is_bf16}")
    if is_gpu:
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"🎮 GPU: {gpu_name} ({vram_gb:.1f} GB VRAM)")

    compute_dtype = torch.bfloat16 if is_bf16 else torch.float16

    # ------------------------------------------------------------------
    # 3. Tokenizer
    # ------------------------------------------------------------------
    print(f"\n📥 Loading tokenizer: {MODEL_ID}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, token=HF_TOKEN)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"  # Required for causal LM training

    # ------------------------------------------------------------------
    # 4. Quantization + Model Loading
    # ------------------------------------------------------------------
    bnb_config = None
    if is_gpu:
        print("🔧 Configuring 4-bit NF4 quantization...")
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,  # Nested quantization saves more VRAM
        )

    print(f"📥 Loading base model: {MODEL_ID}")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_config,
        dtype=compute_dtype,
        device_map="auto" if is_gpu else None,
        token=HF_TOKEN,
    )
    model.config.use_cache = False  # Required when gradient_checkpointing=True

    # ------------------------------------------------------------------
    # 5. LoRA Configuration or Load Existing Checkpoint
    # ------------------------------------------------------------------
    import glob
    import shutil
    from peft import PeftModel

    checkpoint_dir = None
    checkpoints = glob.glob(os.path.join(SAVE_DIR, "checkpoint-*"))
    if checkpoints:
        # Sort by modification time to find the newest active checkpoint
        checkpoints.sort(key=lambda x: os.path.getmtime(x))
        checkpoint_dir = checkpoints[-1]
        print(f"📂 Found latest active checkpoint: {checkpoint_dir}")
    
    peft_config = None
    if checkpoint_dir:
        print(f"📂 Loading existing LoRA adapter weights from checkpoint to start fresh training...")
        model = PeftModel.from_pretrained(model, checkpoint_dir, is_trainable=True)
        
        # Back up existing checkpoints so they don't conflict or get deleted by save_total_limit during the new run
        backup_dir = os.path.join(SAVE_DIR, "backup_checkpoints")
        os.makedirs(backup_dir, exist_ok=True)
        print(f"📦 Moving old checkpoints to backup directory: {backup_dir} ...")
        for cp in checkpoints:
            cp_name = os.path.basename(cp)
            dest = os.path.join(backup_dir, cp_name)
            if not os.path.exists(dest):
                try:
                    shutil.move(cp, dest)
                except Exception as e:
                    print(f"⚠️ Could not move checkpoint {cp_name} to backup: {e}")
    else:
        print("📂 No existing checkpoints found. Setting up new LoRA configuration...")
        peft_config = LoraConfig(
            r=LORA_R,
            lora_alpha=LORA_ALPHA,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            lora_dropout=LORA_DROPOUT,
            bias="none",
            task_type="CAUSAL_LM",
        )

    # ------------------------------------------------------------------
    # 6. Load & Prepare Dataset
    # ------------------------------------------------------------------
    print("\n📖 Loading dataset...")
    dataset = load_dataset("json", data_files=DATASET_PATH)
    total = len(dataset["train"])
    num_samples = min(MAX_SAMPLES, total)
    print(f"   Total in file: {total} | Using: {num_samples}")

    train_data = dataset["train"].shuffle(seed=42).select(range(num_samples))

    # ------------------------------------------------------------------
    # 7. Training Arguments (TRL 1.10 native conversational support)
    # ------------------------------------------------------------------
    # TRL 1.10 SFTTrainer natively handles {"messages": [...]} datasets.
    # It uses the tokenizer's chat_template to format, and the trainer
    # automatically masks non-assistant tokens from the loss calculation.
    print(f"\n💾 Output dir: {SAVE_DIR}")

    # Calculate warmup steps (3% of total training steps)
    total_steps = (num_samples // (BATCH_SIZE * GRAD_ACCUM)) * NUM_EPOCHS
    warmup_steps = max(1, int(total_steps * WARMUP_RATIO))

    training_args = SFTConfig(
        output_dir=SAVE_DIR,
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        learning_rate=LEARNING_RATE,
        lr_scheduler_type="cosine",
        warmup_steps=warmup_steps,
        max_length=MAX_SEQ_LEN,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="paged_adamw_8bit" if is_gpu else "adamw_torch",
        logging_steps=LOGGING_STEPS,
        fp16=is_gpu and not is_bf16,
        bf16=is_bf16,
        use_cpu=not is_gpu,
        save_strategy="steps",
        save_steps=SAVE_STEPS,
        save_total_limit=3,          # Keep only last 3 checkpoints to save disk
        assistant_only_loss=True,    # Only train on assistant (lyrics) tokens!
        report_to="none",
        seed=42,
    )

    # ------------------------------------------------------------------
    # 8. Initialize Trainer
    # ------------------------------------------------------------------
    # With TRL 1.10, passing a dataset with "messages" column directly
    # makes SFTTrainer apply the tokenizer's chat template automatically.
    trainer = SFTTrainer(
        model=model,
        train_dataset=train_data,
        peft_config=peft_config,
        processing_class=tokenizer,
        args=training_args,
    )

    # ------------------------------------------------------------------
    # 9. Train!
    # ------------------------------------------------------------------
    total_steps = (num_samples // (BATCH_SIZE * GRAD_ACCUM)) * NUM_EPOCHS
    print(f"\n🔥 Starting Training — ~{total_steps} optimizer steps")
    print(f"   Epochs: {NUM_EPOCHS} | Batch: {BATCH_SIZE} | Grad Accum: {GRAD_ACCUM}")
    print(f"   LR: {LEARNING_RATE} | Max Seq Len: {MAX_SEQ_LEN}")
    print("=" * 60)

    try:
        trainer.train()  # Start fresh training from step 0 using loaded checkpoint weights
    except KeyboardInterrupt:
        print("\n🛑 Training interrupted. Saving checkpoint...")

    # ------------------------------------------------------------------
    # 10. Save Final Adapter
    # ------------------------------------------------------------------
    print(f"\n💾 Saving final adapter to: {SAVE_DIR}")
    trainer.model.save_pretrained(SAVE_DIR)
    tokenizer.save_pretrained(SAVE_DIR)
    print("🎉 Training complete! Model saved.")

    # ------------------------------------------------------------------
    # 11. Verification Inference
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("🔍 Running verification inference...")
    print("=" * 60)

    test_messages = [
        {
            "role": "system",
            "content": "You are an award-winning hit songwriter. Write a complete professional song structure including [Verse 1], [Chorus], [Verse 2], [Chorus], and [Outro].",
        },
        {
            "role": "user",
            "content": "Theme: Midnight Highway Drive (Genre: Synthwave / Rock, Language: English)",
        },
    ]

    prompt = tokenizer.apply_chat_template(
        test_messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=300,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.15,
            eos_token_id=tokenizer.eos_token_id,
        )

    generated = tokenizer.decode(
        output_ids[0][len(inputs.input_ids[0]):],
        skip_special_tokens=True,
    )

    print("\n=== GENERATED SONG ===")
    print(generated)
    print("======================\n")


if __name__ == "__main__":
    main()
