#!/usr/bin/env python3
"""
Vietnamese Speech Processing Tool
- Speech to Text (using faster-whisper)
- Voice Cloning & Text to Speech (using Coqui XTTS-v2)

All code in a single file for easy deployment on HuggingFace Spaces, Google Colab, or local server.
"""

import os
import sys
import tempfile
import warnings
from pathlib import Path
from typing import Optional, Tuple
import numpy as np

warnings.filterwarnings("ignore")

# Set environment variables for optimization
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Global model cache
_whisper_model = None
_xtts_model = None
_speaker_embedding = None
_gpt_cond_latent = None
_reference_audio_path = None

def install_dependencies():
    """Install required dependencies if not present."""
    try:
        import torch
        import torchaudio
        import gradio
        from faster_whisper import WhisperModel
        from TTS.api import TTS
    except ImportError:
        import subprocess
        packages = [
            "torch",
            "torchaudio", 
            "gradio",
            "faster-whisper",
            "TTS",
            "pydub",
            "numpy",
            "scipy"
        ]
        for pkg in packages:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

try:
    import torch
    import torchaudio
    import gradio as gr
    from faster_whisper import WhisperModel
except ImportError:
    install_dependencies()
    import torch
    import torchaudio
    import gradio as gr
    from faster_whisper import WhisperModel

def get_device():
    """Get the best available device."""
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"

def get_compute_type():
    """Get optimal compute type based on device."""
    if torch.cuda.is_available():
        if torch.cuda.get_device_capability()[0] >= 7:
            return "float16"
        return "int8"
    return "int8"

def load_whisper_model():
    """Load and cache the Whisper model for speech recognition."""
    global _whisper_model
    if _whisper_model is None:
        device = get_device()
        compute_type = get_compute_type()
        print(f"Loading Whisper model on {device} with {compute_type}...")
        _whisper_model = WhisperModel(
            "large-v3",
            device=device,
            compute_type=compute_type,
            download_root=None,
            local_files_only=False
        )
        print("Whisper model loaded successfully!")
    return _whisper_model

def load_xtts_model():
    """Load and cache the XTTS-v2 model for voice cloning."""
    global _xtts_model
    if _xtts_model is None:
        try:
            from TTS.tts.configs.xtts_config import XttsConfig
            from TTS.tts.models.xtts import Xtts
            
            device = get_device()
            print(f"Loading XTTS-v2 model on {device}...")
            
            # Download and load XTTS model
            from TTS.utils.manage import ModelManager
            from TTS.utils.synthesizer import Synthesizer
            
            model_name = "tts_models/multilingual/multi-dataset/xtts_v2"
            
            from TTS.api import TTS
            _xtts_model = TTS(model_name=model_name, progress_bar=True)
            
            if device == "cuda":
                _xtts_model = _xtts_model.to(device)
            
            print("XTTS-v2 model loaded successfully!")
        except Exception as e:
            print(f"Error loading XTTS model: {e}")
            raise
    return _xtts_model

def process_audio_for_cloning(audio_path: str) -> Tuple[Optional[str], str]:
    """Process and validate audio file for voice cloning."""
    if audio_path is None:
        return None, "No audio file provided."
    
    try:
        waveform, sample_rate = torchaudio.load(audio_path)
        duration = waveform.shape[1] / sample_rate
        
        # Check duration (1-5 minutes recommended)
        if duration < 10:
            return None, f"Audio too short ({duration:.1f}s). Please provide at least 10 seconds of audio for better results."
        
        if duration > 600:
            return None, f"Audio too long ({duration:.1f}s). Please provide audio under 10 minutes."
        
        # Convert to mono if stereo
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)
        
        # Resample to 22050 Hz if needed (XTTS requirement)
        if sample_rate != 22050:
            resampler = torchaudio.transforms.Resample(sample_rate, 22050)
            waveform = resampler(waveform)
        
        # Save processed audio
        temp_path = tempfile.mktemp(suffix=".wav")
        torchaudio.save(temp_path, waveform, 22050)
        
        return temp_path, f"Audio processed successfully! Duration: {duration:.1f} seconds"
    
    except Exception as e:
        return None, f"Error processing audio: {str(e)}"

def speech_to_text(audio_path: str) -> str:
    """Convert Vietnamese speech to text using faster-whisper."""
    if audio_path is None:
        return "Please upload an audio file first."
    
    try:
        model = load_whisper_model()
        
        segments, info = model.transcribe(
            audio_path,
            language="vi",
            beam_size=5,
            best_of=5,
            temperature=0.0,
            condition_on_previous_text=True,
            vad_filter=True,
            vad_parameters=dict(
                min_silence_duration_ms=500,
                speech_pad_ms=400
            )
        )
        
        transcription = " ".join([segment.text.strip() for segment in segments])
        
        if not transcription:
            return "No speech detected in the audio."
        
        return transcription
    
    except Exception as e:
        return f"Error during transcription: {str(e)}"

def clone_voice_and_generate(
    reference_audio: str,
    text: str,
    output_format: str = "wav"
) -> Tuple[Optional[str], str]:
    """Clone voice from reference audio and generate speech."""
    global _speaker_embedding, _gpt_cond_latent, _reference_audio_path
    
    if reference_audio is None:
        return None, "Please upload a reference audio file for voice cloning."
    
    if not text or text.strip() == "":
        return None, "Please enter text to synthesize."
    
    text = text.strip()
    if len(text) > 1000:
        return None, "Text too long. Please limit to 1000 characters."
    
    try:
        # Process reference audio
        processed_audio, status = process_audio_for_cloning(reference_audio)
        if processed_audio is None:
            return None, status
        
        # Load XTTS model
        tts = load_xtts_model()
        
        # Generate output path
        output_path = tempfile.mktemp(suffix=f".{output_format}")
        
        # Generate speech with cloned voice
        print(f"Generating speech for: {text[:50]}...")
        
        tts.tts_to_file(
            text=text,
            file_path=output_path,
            speaker_wav=processed_audio,
            language="vi",
            split_sentences=True
        )
        
        # Convert to mp3 if requested
        if output_format == "mp3":
            try:
                from pydub import AudioSegment
                audio = AudioSegment.from_wav(output_path.replace(".mp3", ".wav"))
                audio.export(output_path, format="mp3", bitrate="192k")
            except ImportError:
                # Fallback: keep as wav if pydub not available
                output_path = output_path.replace(".mp3", ".wav")
        
        # Cleanup temp file
        if os.path.exists(processed_audio):
            os.remove(processed_audio)
        
        return output_path, "Speech generated successfully!"
    
    except Exception as e:
        import traceback
        traceback.print_exc()
        return None, f"Error generating speech: {str(e)}"

def create_gradio_interface():
    """Create the Gradio web interface."""
    
    # Custom CSS for better UI
    css = """
    .container {
        max-width: 1200px;
        margin: auto;
    }
    .warning-box {
        background-color: #fff3cd;
        border: 1px solid #ffc107;
        border-radius: 5px;
        padding: 10px;
        margin: 10px 0;
    }
    .info-box {
        background-color: #d1ecf1;
        border: 1px solid #17a2b8;
        border-radius: 5px;
        padding: 10px;
        margin: 10px 0;
    }
    """
    
    with gr.Blocks(css=css, title="Vietnamese Speech Processing Tool") as demo:
        gr.Markdown("""
        # 🎙️ Vietnamese Speech Processing Tool
        
        This tool provides:
        - **Speech to Text**: Convert Vietnamese audio to text using Faster-Whisper
        - **Voice Cloning & TTS**: Clone a voice from audio and generate speech using XTTS-v2
        
        ---
        """)
        
        # Legal notice
        gr.Markdown("""
        <div class="warning-box">
        ⚠️ <b>Legal Notice:</b>
        <ul>
        <li>You must own the rights to any voice you clone or have explicit consent from the voice owner.</li>
        <li>Voice cloning for impersonation or fraudulent purposes is strictly prohibited.</li>
        <li>By using this tool, you agree to use it responsibly and ethically.</li>
        </ul>
        </div>
        """)
        
        with gr.Tabs():
            # Tab 1: Speech to Text
            with gr.TabItem("🎤 Speech to Text"):
                gr.Markdown("""
                ### Convert Vietnamese Audio to Text
                Upload an audio file containing Vietnamese speech to transcribe it to text.
                """)
                
                with gr.Row():
                    with gr.Column(scale=1):
                        stt_audio_input = gr.Audio(
                            label="Upload Vietnamese Audio",
                            type="filepath",
                            sources=["upload", "microphone"]
                        )
                        stt_button = gr.Button("🎯 Transcribe", variant="primary")
                    
                    with gr.Column(scale=1):
                        stt_output = gr.Textbox(
                            label="Transcribed Text",
                            placeholder="Transcription will appear here...",
                            lines=10
                        )
                
                stt_button.click(
                    fn=speech_to_text,
                    inputs=[stt_audio_input],
                    outputs=[stt_output]
                )
                
                gr.Markdown("""
                <div class="info-box">
                ℹ️ <b>Tips:</b>
                <ul>
                <li>For best results, use clear audio with minimal background noise.</li>
                <li>Supported formats: WAV, MP3, M4A, FLAC, OGG</li>
                <li>The model automatically detects and processes Vietnamese speech.</li>
                </ul>
                </div>
                """)
            
            # Tab 2: Voice Cloning & TTS
            with gr.TabItem("🗣️ Voice Cloning & TTS"):
                gr.Markdown("""
                ### Clone Voice and Generate Speech
                Upload a reference audio (1-5 minutes) to clone the voice, then enter text to generate speech.
                """)
                
                with gr.Row():
                    with gr.Column(scale=1):
                        clone_audio_input = gr.Audio(
                            label="Reference Audio for Voice Cloning (1-5 minutes recommended)",
                            type="filepath",
                            sources=["upload", "microphone"]
                        )
                        
                        clone_text_input = gr.Textbox(
                            label="Text to Synthesize (Vietnamese)",
                            placeholder="Nhập văn bản tiếng Việt cần tổng hợp...",
                            lines=5,
                            max_lines=10
                        )
                        
                        output_format = gr.Radio(
                            choices=["wav", "mp3"],
                            value="wav",
                            label="Output Format"
                        )
                        
                        clone_button = gr.Button("🎵 Generate Speech", variant="primary")
                    
                    with gr.Column(scale=1):
                        clone_status = gr.Textbox(
                            label="Status",
                            placeholder="Status will appear here..."
                        )
                        clone_audio_output = gr.Audio(
                            label="Generated Audio",
                            type="filepath"
                        )
                
                clone_button.click(
                    fn=clone_voice_and_generate,
                    inputs=[clone_audio_input, clone_text_input, output_format],
                    outputs=[clone_audio_output, clone_status]
                )
                
                gr.Markdown("""
                <div class="info-box">
                ℹ️ <b>Tips for Better Voice Cloning:</b>
                <ul>
                <li>Use 1-5 minutes of clear speech from the target voice.</li>
                <li>Avoid background music or noise in the reference audio.</li>
                <li>The reference audio should contain only one speaker.</li>
                <li>Higher quality reference audio produces better results.</li>
                </ul>
                </div>
                """)
            
            # Tab 3: About
            with gr.TabItem("ℹ️ About"):
                gr.Markdown("""
                ### About This Tool
                
                This is an open-source Vietnamese speech processing tool that runs entirely offline.
                
                #### Models Used:
                - **Speech Recognition**: Faster-Whisper (based on OpenAI Whisper)
                - **Voice Cloning & TTS**: Coqui XTTS-v2
                
                #### Features:
                - ✅ 100% offline processing
                - ✅ No API keys required
                - ✅ GPU acceleration (optional)
                - ✅ Open-source models only
                
                #### System Requirements:
                - Python 3.8+
                - 8GB+ RAM (16GB recommended)
                - GPU with 6GB+ VRAM (optional, for faster processing)
                
                #### Deployment:
                This tool can be deployed on:
                - HuggingFace Spaces (GPU or CPU)
                - Google Colab (with GPU)
                - Local server
                
                ---
                
                **Disclaimer**: This tool is for educational and personal use only. 
                Users are responsible for ensuring they have proper rights and consent 
                for any voice cloning activities.
                """)
        
        # Footer
        gr.Markdown("""
        ---
        <center>
        Made with ❤️ using Gradio, Faster-Whisper, and Coqui TTS
        </center>
        """)
    
    return demo

def main():
    """Main entry point."""
    print("=" * 60)
    print("Vietnamese Speech Processing Tool")
    print("=" * 60)
    print(f"Device: {get_device()}")
    print(f"Compute Type: {get_compute_type()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    print("=" * 60)
    
    # Preload models
    print("\nPreloading models (this may take a few minutes)...")
    try:
        load_whisper_model()
    except Exception as e:
        print(f"Warning: Could not preload Whisper model: {e}")
    
    try:
        load_xtts_model()
    except Exception as e:
        print(f"Warning: Could not preload XTTS model: {e}")
    
    print("\nStarting web interface...")
    
    # Create and launch Gradio interface
    demo = create_gradio_interface()
    
    # Launch with settings optimized for different environments
    demo.queue(max_size=10)
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True,
        enable_queue=True
    )

if __name__ == "__main__":
    main()