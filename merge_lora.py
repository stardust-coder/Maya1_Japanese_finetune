from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE_MODEL_PATH = "/home/issey.sukeda/maya1"          # 元の Maya-1-Voice
LORA_MODEL_PATH = "/home/issey.sukeda/maya1/outputs/maya1voice-ja-ft/checkpoint-2000"          # peft Trainer の output_dir
MERGED_OUTPUT_DIR = "/home/issey.sukeda/maya1/outputs/maya1voice-ja-lora-merged"  # 新しい保存先

print("🚀 Loading base model...")
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_PATH,
    torch_dtype="auto",
    trust_remote_code=True,
)

print("🧩 Loading LoRA adapter...")
lora_model = PeftModel.from_pretrained(
    base_model,
    LORA_MODEL_PATH,
)

print("🧬 Merging LoRA into base weights...")
merged_model = lora_model.merge_and_unload()  # ここで LoRA が重みにマージされる

print("💾 Saving merged model...")
merged_model.save_pretrained(MERGED_OUTPUT_DIR)

# tokenizer は元のものをコピーするだけでOK（LoRA では変わっていないはず）
tokenizer = AutoTokenizer.from_pretrained(
    BASE_MODEL_PATH,
    trust_remote_code=True,
)
tokenizer.save_pretrained(MERGED_OUTPUT_DIR)

print("✅ Done! merged model saved to:", MERGED_OUTPUT_DIR)
