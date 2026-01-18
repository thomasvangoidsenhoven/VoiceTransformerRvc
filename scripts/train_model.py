#!/usr/bin/env python3
"""
Train a custom RVC voice model from audio samples.

Usage:
    python scripts/train_model.py --name "MyVoice" --audio-dir audio/training/
    python scripts/train_model.py --name "GameCharacter" --audio-dir /path/to/samples --epochs 300
"""

import argparse
import sys
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.voice_transformer.trainer import VoiceTrainer


def main():
    parser = argparse.ArgumentParser(
        description="Train a custom RVC voice model",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Train from a directory of audio files
  python scripts/train_model.py --name "MyVoice" --audio-dir audio/training/

  # Train with custom settings
  python scripts/train_model.py --name "GameChar" --audio-dir samples/ --epochs 300 --batch-size 4

  # Use specific audio files
  python scripts/train_model.py --name "Voice1" --audio sample1.wav sample2.wav sample3.wav

Tips for best results:
  - Use 10-30 minutes of clean audio (no background noise/music)
  - Audio should be clear speech at consistent volume
  - RMVPE pitch extraction (default) gives best quality
  - 200-500 epochs usually sufficient
        """,
    )

    parser.add_argument(
        "--name", "-n",
        required=True,
        help="Name for the new voice model",
    )
    parser.add_argument(
        "--audio-dir", "-d",
        type=Path,
        help="Directory containing training audio files",
    )
    parser.add_argument(
        "--audio", "-a",
        nargs="+",
        type=Path,
        help="Individual audio files for training",
    )
    parser.add_argument(
        "--output-dir", "-o",
        type=Path,
        default=Path("models"),
        help="Directory to save trained model (default: models/)",
    )
    parser.add_argument(
        "--epochs", "-e",
        type=int,
        default=300,
        help="Number of training epochs (default: 300)",
    )
    parser.add_argument(
        "--batch-size", "-b",
        type=int,
        default=8,
        help="Training batch size (default: 8)",
    )
    parser.add_argument(
        "--sample-rate", "-sr",
        type=int,
        default=40000,
        choices=[32000, 40000],
        help="Target sample rate (default: 40000)",
    )
    parser.add_argument(
        "--f0-method", "-f0",
        default="rmvpe",
        choices=["rmvpe", "fcpe", "crepe"],
        help="Pitch extraction method (default: rmvpe)",
    )
    parser.add_argument(
        "--vocoder", "-v",
        default="refine_gan",
        choices=["hifi_gan", "mrf_hifi_gan", "refine_gan"],
        help="Vocoder for synthesis (default: refine_gan - best quality)",
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Only prepare the dataset, don't start training",
    )
    parser.add_argument(
        "--info",
        action="store_true",
        help="Show training configuration info and exit",
    )

    args = parser.parse_args()

    # Validate inputs
    if not args.audio_dir and not args.audio:
        parser.error("Either --audio-dir or --audio must be specified")

    # Initialize trainer
    trainer = VoiceTrainer(
        model_name=args.name,
        output_dir=args.output_dir,
        sample_rate=args.sample_rate,
        f0_method=args.f0_method,
        vocoder=args.vocoder,
    )

    # Add training data
    if args.audio_dir:
        if not args.audio_dir.is_dir():
            print(f"Error: {args.audio_dir} is not a directory")
            sys.exit(1)
        trainer.add_training_directory(args.audio_dir)

    if args.audio:
        for audio_file in args.audio:
            if not audio_file.exists():
                print(f"Warning: {audio_file} not found, skipping")
                continue
            trainer.add_training_audio(audio_file)

    # Show info
    info = trainer.get_training_info()
    print("\n" + "=" * 50)
    print("Training Configuration")
    print("=" * 50)
    print(f"Model name:     {info['model_name']}")
    print(f"Output dir:     {info['output_dir']}")
    print(f"Sample rate:    {info['sample_rate']} Hz")
    print(f"F0 method:      {info['f0_method']}")
    print(f"Vocoder:        {info['vocoder']}")
    print(f"Audio files:    {info['num_files']}")
    print(f"Total duration: {info['total_duration_minutes']} minutes")
    print("=" * 50 + "\n")

    if info['num_files'] == 0:
        print("Error: No audio files found for training")
        sys.exit(1)

    if info['total_duration_minutes'] < 5:
        print("Warning: Less than 5 minutes of audio. Results may be poor.")
        print("Recommended: 10-30 minutes of clean speech audio.\n")

    if args.info:
        print("Files to be used for training:")
        for f in info['training_data']:
            print(f"  - {f}")
        sys.exit(0)

    if args.prepare_only:
        print("Note: --prepare-only is deprecated. Ultimate-RVC handles preprocessing automatically.")
        print("Run without --prepare-only to start full training pipeline.")
        sys.exit(0)

    # Start training (includes preprocessing, feature extraction, and training)
    model_path = trainer.train(
        epochs=args.epochs,
        batch_size=args.batch_size,
    )

    print(f"\nTraining complete! Model saved to: {model_path}")
    print("\nTo use your model:")
    print(f"  python scripts/convert_file.py --model {model_path} --input audio.wav")


if __name__ == "__main__":
    main()
