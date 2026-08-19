import os
import torch
import state

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
ADAPTER_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "models", "qwen_lyrics_adapter")

def generate_lyrics(prompt: str, genre: str, language: str) -> str:
    """Generate professional full-length lyrics ([Verse], [Chorus], [Outro])
    using fine-tuned Qwen 2.5 1.5B Instruct model (or base model / Gemini API fallback).
    """
    print("[Step 1/4] Generating professional full-length lyrics with Qwen 2.5...")
    
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import PeftModel
        
        base_model_name = "Qwen/Qwen2.5-1.5B-Instruct"
        
        # Check if fine-tuned LoRA adapter exists locally
        if os.path.exists(ADAPTER_PATH):
            print(f"[Step 1/4 Info] Loading Fine-Tuned Lyrics Adapter from: {ADAPTER_PATH}")
            tokenizer = AutoTokenizer.from_pretrained(ADAPTER_PATH)
            base_model = AutoModelForCausalLM.from_pretrained(
                base_model_name,
                torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
                device_map="auto" if DEVICE == "cuda" else None
            )
            model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
        else:
            print("[Step 1/4 Info] Local fine-tuned adapter not found. Loading base Qwen 2.5 model...")
            tokenizer = AutoTokenizer.from_pretrained(base_model_name)
            model = AutoModelForCausalLM.from_pretrained(
                base_model_name,
                torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
                device_map="auto" if DEVICE == "cuda" else None
            )
        
        if language == "hi":
            sys_msg = "आप एक बेहतरीन पेशेवर बॉलीवुड गीतकार हैं। एक पूरा पेशेवर हिंदी गाना लिखें जिसमें [मुखड़ा], [अंतरा 1], [कोरस], [अंतरा 2], और [Outro] शामिल हों।"
            user_msg = f"विषय: {prompt} (Genre: {genre}, Language: Hindi)"
        else:
            sys_msg = "You are an award-winning hit songwriter. Write a complete professional song structure including [Verse 1], [Chorus], [Verse 2], [Chorus], and [Outro]."
            user_msg = f"Theme: {prompt} (Genre: {genre}, Language: English)"
            
        messages = [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user_msg}
        ]
        
        text_input = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        model_inputs = tokenizer([text_input], return_tensors="pt").to(DEVICE)
        
        with torch.inference_mode():
            generated_ids = model.generate(
                **model_inputs,
                max_new_tokens=400,
                temperature=0.7,
                do_sample=True,
            )
            
        generated_ids = [
            output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ]
        lyrics = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()
        
        del model, tokenizer, model_inputs
        state.clear_gpu_memory()
        
        print(f"[Step 1/4] Professional Lyrics generated via Qwen 2.5:\n{lyrics}")
        return lyrics
        
    except Exception as qwen_err:
        print(f"[Step 1/4 Warning] Qwen 2.5 generation failed/unavailable ({qwen_err}). Falling back to Gemini API...")
        
    from google import genai
    from google.genai import types
    from dotenv import load_dotenv
    
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or api_key == "your_api_key_here":
        if language == "hi":
            return """[मुखड़ा]
चांदनी रातों में बहती हवा,
दिल के नगर में नया एक समां।

[कोरस]
ओ मेरे हमनवा, ओ मेरे रहगुज़र,
तेरी राहों पे ही ठहरी नज़र।

[अंतरा 1]
भीगी सड़कों पे तेरा हाथ हो,
हर मोड़ पर बस तेरा साथ हो।

[Outro]
तू ही मेरी दुआ, तू ही मेरी वफ़ा..."""
        else:
            return """[Verse 1]
Raindrops fall on the quiet street,
Cold wind whispers in the summer heat.

[Chorus]
Oh, the storm rolls on through the dark night,
Searching for a single ray of light.

[Verse 2]
Streetlights flicker in the hazy mist,
Remembering the sweet magic of your kiss.

[Outro]
As the clouds begin to clear,
I still feel you near."""
            
    client = genai.Client(api_key=api_key)
    if language == "hi":
        system_instruction = "आप एक बेहतरीन पेशेवर बॉलीवुड गीतकार हैं। एक पूरा पेशेवर हिंदी गाना लिखें जिसमें [मुखड़ा], [अंतरा 1], [कोरस], [अंतरा 2], और [Outro] शामिल हों।"
        user_prompt = f"विषय: {prompt} (Genre: {genre})"
    else:
        system_instruction = "You are an award-winning hit songwriter. Write a complete professional song structure including [Verse 1], [Chorus], [Verse 2], [Chorus], and [Outro]."
        user_prompt = f"Write a professional song matching this mood/theme: {prompt} (Genre: {genre})"
        
    response = client.models.generate_content(
        model="gemini-3.5-flash",
        contents=f"{system_instruction}\n\n{user_prompt}",
        config=types.GenerateContentConfig(
            temperature=0.7,
            max_output_tokens=500,
        )
    )
    
    lyrics = response.text.strip()
    print(f"[Step 1/4] Professional Lyrics generated via Gemini API:\n{lyrics}")
    return lyrics
