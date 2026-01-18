# VoiceTransformerRvc

Transform your voice into any character's voice using RVC (Retrieval-based Voice Conversion) in PyTorch.

## Features

- **Train Custom Voice Models** - Create voice models from any audio samples
- **File Conversion** - Convert audio files to the target voice
- **Real-time Conversion** - Live microphone voice transformation
- **GPU Accelerated** - CUDA support for fast inference

## Requirements

- Python 3.12+
- NVIDIA GPU with CUDA support (recommended)
- Windows or Linux

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/yourusername/VoiceTransformerRvc.git
cd VoiceTransformerRvc
```

### 2. Create a virtual environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Linux/Mac
source venv/bin/activate
```

### 3. Install dependencies

```bash
# Install PyTorch with CUDA support first
pip install torch==2.7.0+cu128 torchaudio==2.7.0+cu128 --index-url https://download.pytorch.org/whl/cu128

# Install Ultimate-RVC and other dependencies
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
```

**CPU-only installation** (slower, but works without GPU):
```bash
pip install torch torchaudio
pip install ultimate-rvc sounddevice soundfile numpy
```

## Quick Start

### Using an Existing Model

1. Download an RVC model (`.pth` file) and place it in the `models/` folder

2. Convert an audio file:
```bash
python scripts/convert_file.py --model models/voice.pth --input my_audio.wav
```

3. For real-time voice conversion:
```bash
python scripts/realtime_convert.py --model models/voice.pth
```

### Training Your Own Model

1. Collect 10-30 minutes of clean audio from the target voice
   - Clear speech without background noise or music
   - Consistent volume and audio quality
   - WAV, MP3, or FLAC format

2. Place audio files in `audio/training/`

3. Train the model:
```bash
python scripts/train_model.py --name "MyVoice" --audio-dir audio/training/
```

4. Use the trained model:
```bash
python scripts/convert_file.py --model models/MyVoice.pth --input audio.wav
```

## Usage

### Convert Audio Files

```bash
# Basic conversion
python scripts/convert_file.py --model models/voice.pth --input song.wav

# With pitch adjustment (male to female: +12, female to male: -12)
python scripts/convert_file.py --model models/voice.pth --input voice.wav --pitch 12

# Batch convert a directory
python scripts/convert_file.py --model models/voice.pth --input-dir audio/input/ --output-dir audio/output/
```

### Real-time Voice Conversion

```bash
# List available audio devices
python scripts/realtime_convert.py --list-devices

# Start real-time conversion
python scripts/realtime_convert.py --model models/voice.pth

# With specific devices and pitch shift
python scripts/realtime_convert.py --model models/voice.pth --input-device 1 --output-device 2 --pitch 5
```

**Tips for real-time conversion:**
- Use headphones to prevent audio feedback
- Speak clearly at a consistent volume
- Adjust `--pitch` for gender conversion

### Training a Custom Model

```bash
# Train from a directory of audio files
python scripts/train_model.py --name "MyVoice" --audio-dir audio/training/

# Train with custom settings
python scripts/train_model.py --name "GameChar" --audio-dir samples/ --epochs 300 --batch-size 4

# Show training info without starting
python scripts/train_model.py --name "TestVoice" --audio-dir samples/ --info
```

## Python API

### Voice Conversion

```python
from src.voice_transformer import VoiceConverter

# Initialize and load model
converter = VoiceConverter(device="cuda")
converter.load_model("models/voice.pth")

# Convert a file
converter.convert_file(
    input_path="input.wav",
    output_path="output.wav",
    pitch_shift=0,  # Semitones (-12 to +12)
)

# Batch conversion
converter.convert_batch(
    input_dir="audio/input",
    output_dir="audio/output",
)
```

### Training

```python
from src.voice_transformer import VoiceTrainer

# Initialize trainer
trainer = VoiceTrainer(
    model_name="MyVoice",
    output_dir="models",
)

# Add training data
trainer.add_training_directory("audio/training/")

# Prepare dataset and train
trainer.prepare_dataset()
trainer.train(epochs=300, batch_size=8)
```

### Real-time Conversion

```python
from src.voice_transformer import RealtimeConverter

# Initialize
converter = RealtimeConverter(device="cuda")
converter.load_model("models/voice.pth")

# List devices
print(converter.list_audio_devices())

# Start conversion
converter.start(pitch_shift=0)

# ... speak into microphone ...

# Stop
converter.stop()
```

## Project Structure

```
VoiceTransformerRvc/
├── README.md              # This file
├── requirements.txt       # Python dependencies
├── pyproject.toml         # Project configuration
├── src/
│   └── voice_transformer/
│       ├── __init__.py
│       ├── converter.py   # Voice conversion wrapper
│       ├── trainer.py     # Model training utilities
│       └── realtime.py    # Real-time conversion
├── models/                # Trained RVC models (.pth files)
├── audio/
│   ├── input/             # Input audio files
│   ├── output/            # Converted audio output
│   └── training/          # Audio samples for training
└── scripts/
    ├── train_model.py     # Training CLI
    ├── convert_file.py    # File conversion CLI
    └── realtime_convert.py # Real-time conversion CLI
```

## Training Tips

For best results when training custom voice models:

1. **Audio Quality**: Use clean audio without background noise, music, or reverb
2. **Duration**: 10-30 minutes of speech is ideal
3. **Consistency**: Audio should have consistent volume and quality
4. **Content**: Clear speech works better than singing
5. **Format**: WAV or FLAC preferred over MP3
6. **Pitch Extraction**: RMVPE (default) gives the best quality

## Troubleshooting

### CUDA out of memory
- Reduce batch size: `--batch-size 4` or `--batch-size 2`
- Use CPU: `--device cpu` (slower)

### Model not found
- Ensure the model path is correct
- Check if the file has `.pth` extension

### No audio devices found
- Install audio drivers
- Check `python scripts/realtime_convert.py --list-devices`

### Import errors
- Ensure you installed all dependencies
- Check Python version (3.12+ required)

## Resources

- [Ultimate-RVC](https://github.com/JackismyShephard/ultimate-rvc) - The underlying RVC implementation
- [RVC Project](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI) - Original RVC WebUI
- [Hugging Face RVC Models](https://huggingface.co/models?other=rvc) - Pre-trained models

## License

MIT License
