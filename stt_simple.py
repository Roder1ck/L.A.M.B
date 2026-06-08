import os
from faster_whisper import WhisperModel

# Use a small model for testing in a standard Codespace CPU environment
MODEL_SIZE = "base" 
WHISPER_MODEL_DIR = "models/whisper"

def run_speech_to_text(audio_file_path):
    if not os.path.exists(audio_file_path):
        print(f"❌ Error: Audio file '{audio_file_path}' not found!")
        return

    print(f"Loading Whisper '{MODEL_SIZE}' model (saving to {WHISPER_MODEL_DIR})...")
    
    # Run on CPU with INT8 optimization for maximum performance in a container
    model = WhisperModel(
        MODEL_SIZE, 
        device="cpu", 
        compute_type="int8", 
        download_root=WHISPER_MODEL_DIR
    )
    
    print(f"Transcribing audio file: {audio_file_path}...\n")
    segments, info = model.transcribe(audio_file_path, beam_size=5)
    
    print(f"--- Results ---")
    print(f"Detected Language: {info.language} (Confidence: {info.language_probability:.2%})")
    print(f"Transcript:")
    
    # Iterate and print out the spoken segments with timestamps
    for segment in segments:
        print(f"[{segment.start:.2f}s -> {segment.end:.2f}s]: {segment.text}")

if __name__ == "__main__":
    # Let's point it to a test audio file
    TEST_AUDIO = "test.wav"
    
    run_speech_to_text(TEST_AUDIO)