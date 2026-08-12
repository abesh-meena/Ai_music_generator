import os
import torch
import state

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def generate_lyrics(prompt: str, genre: str, language: str) -> str:
    """Generate lyrics using Qwen 2.5 1.5B Instruct Open-Source LLM.
    Falls back to Gemini API if local model is unavailable.
    
    Returns: A string containing 4 lines of lyrics.
    """
    print("[Step 1/4] Generating lyrics with Open-Source Qwen 2.5 Instruct...")
    
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        model_name = "Qwen/Qwen2.5-1.5B-Instruct"
        
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
            device_map="auto" if DEVICE == "cuda" else None
        )
        
        if language == "hi":
            sys_msg = "आप एक बेहतरीन हिंदी गीतकार हैं। दिए गए विषय पर 4 पंक्तियों का एक सुंदर और काव्यात्मक हिंदी गीत लिखें।"
            user_msg = f"विषय: {prompt} (Genre: {genre}). केवल 4 पंक्तियां ही लिखें।"
        else:
            sys_msg = "You are a professional songwriter. Write a short, poetic 4-line song."
            user_msg = f"Theme: {prompt} (Genre: {genre}). Output exactly 4 lines of lyrics."
            
        messages = [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user_msg}
        ]
        
        text_input = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        model_inputs = tokenizer([text_input], return_tensors="pt").to(DEVICE)
        
        with torch.inference_mode():
            generated_ids = model.generate(
                **model_inputs,
                max_new_tokens=128,
                temperature=0.7,
                do_sample=True,
            )
            
        generated_ids = [
            output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ]
        lyrics = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()
        
        del model, tokenizer, model_inputs
        state.clear_gpu_memory()
        
        lines = [line.strip() for line in lyrics.split('\n') if line.strip()]
        capped_lyrics = '\n'.join(lines[:4])
        print(f"[Step 1/4] Lyrics generated via Qwen 2.5:\n{capped_lyrics}")
        return capped_lyrics
        
    except Exception as qwen_err:
        print(f"[Step 1/4 Warning] Qwen 2.5 generation failed/unavailable ({qwen_err}). Falling back to Gemini API...")
        
    from google import genai
    from google.genai import types
    from dotenv import load_dotenv
    
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or api_key == "your_api_key_here":
        if language == "hi":
            return "चांदनी रातों में बहती हवा,\nदिल के नगर में नया एक समां।\nसपनों के पंखों पे उड़े आशियां,\nतू ही तो है मेरी अपनी जहां।"
        else:
            return "Underneath the starry glowing sky,\nWatching all the quiet moments fly.\nFeel the rhythm moving through the night,\nEverything is shining super bright."
            
    client = genai.Client(api_key=api_key)
    if language == "hi":
        system_instruction = "आप एक बेहतरीन हिंदी गीतकार हैं। दिए गए विषय पर 4 पंक्तियों का एक सुंदर, अर्थपूर्ण और काव्यात्मक हिंदी गीत (Devanagari script में) लिखें। केवल 4 पंक्तियां ही आउटपुट में दें।"
        user_prompt = f"विषय: {prompt}"
    else:
        system_instruction = "You are a professional songwriter. Write a short, poetic song with exactly 4 lines in English. Only output the 4 lines of lyrics, nothing else."
        user_prompt = f"Write a song matching this mood/theme: {prompt}"
        
    response = client.models.generate_content(
        model="gemini-3.5-flash",
        contents=f"{system_instruction}\n\n{user_prompt}",
        config=types.GenerateContentConfig(
            temperature=0.7,
            max_output_tokens=150,
        )
    )
    
    lyrics = response.text.strip()
    lines = [line.strip() for line in lyrics.split('\n') if line.strip()]
    capped_lyrics = '\n'.join(lines[:4])
    print(f"[Step 1/4] Lyrics generated via Gemini.\n{capped_lyrics}")
    return capped_lyrics
