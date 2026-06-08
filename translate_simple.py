import os
import ctranslate2
import transformers

# Configured specifically for English to Spanish
MODEL_ID = "Helsinki-NLP/opus-mt-en-es"
OUTPUT_DIR = "models/opus-mt-en-es-ct2"

def setup_model():
    """Downloads the Hugging Face model and converts it cleanly via TransformersConverter."""
    print(f"Downloading and converting {MODEL_ID}...")
    
    # Using TransformersConverter so it seamlessly reads the Hugging Face structure
    converter = ctranslate2.converters.TransformersConverter(MODEL_ID)
    converter.convert(OUTPUT_DIR, force=True)
    
    print(f"\n🎉 Success! Model converted and saved to: {OUTPUT_DIR}")

def translate_text(text):
    """Loads the optimized CTranslate2 model and processes the translation."""
    if not os.path.exists(OUTPUT_DIR):
        setup_model()
        
    # Load the tokenizer from Hugging Face and the translator from CTranslate2
    tokenizer = transformers.AutoTokenizer.from_pretrained(MODEL_ID)
    translator = ctranslate2.Translator(OUTPUT_DIR, device="cpu")
    
    # Turn text into the token format CTranslate2 expects
    source_tokens = tokenizer.convert_ids_to_tokens(tokenizer.encode(text))
    
    # Run the translation batch
    results = translator.translate_batch([source_tokens])
    
    # Turn the translated tokens back into human-readable text
    target_tokens = results[0].hypotheses[0]
    translated_text = tokenizer.decode(tokenizer.convert_tokens_to_ids(target_tokens), skip_special_tokens=True)
    
    return translated_text

if __name__ == "__main__":
    # Check if the converted model folder exists yet
    if not os.path.exists(OUTPUT_DIR):
        setup_model()
        
    # Launch interactive terminal testing
    print("\n==============================================")
    print("🤖 English to Spanish Translation Testbench")
    print("Type a sentence and press Enter (Type 'exit' to quit)")
    print("==============================================")
    
    while True:
        try:
            user_input = input("\nEnglish: ").strip()
            if user_input.lower() in ['exit', 'quit', 'q']:
                break
            if not user_input:
                continue
                
            translation = translate_text(user_input)
            print(f"Spanish: {translation}")
            
        except KeyboardInterrupt:
            break