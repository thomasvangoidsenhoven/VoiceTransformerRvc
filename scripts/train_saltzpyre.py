#!/usr/bin/env python3
"""
Saltzpyre Bot Voice Trainer

Train a voice model for the Saltzpyre character from Warhammer: Vermintide.

Usage:
    python scripts/train_saltzpyre.py                  # Full training (skips completed steps)
    python scripts/train_saltzpyre.py --dry-run        # Validate config only
    python scripts/train_saltzpyre.py --epochs 50      # Override epochs
    python scripts/train_saltzpyre.py --force          # Force re-run all steps
    python scripts/train_saltzpyre.py --force extract  # Force only feature extraction

Model will be saved as "Saltzpyre_v5" in Ultimate-RVC's output directory.

 INFERENCE:
 # Activate venv first
  venv/Scripts/activate
  python scripts/convert_file.py --model Saltzpyre_v5 --input test.wav
"""

import argparse
import sys
from pathlib import Path


# =============================================================================
# CONFIGURATION
# =============================================================================
# Pre-configured settings for Saltzpyre voice training

# Model identification
MODEL_NAME = "Saltzpyre_v6"  # v5 because v4 failed with REFINE_GAN at 32K

# Audio source
AUDIO_DIR = Path("audio/training/saltzpyre")

# Training parameters
DEFAULT_EPOCHS = 600      # Quick test run (increase for production)
DEFAULT_BATCH_SIZE = 8   # Adjust based on VRAM (lower if OOM)
SAVE_INTERVAL = 50       # Save checkpoint every N epochs

# Best quality settings
F0_METHOD = "rmvpe"      # Best pitch extraction
VOCODER = "refine_gan"   # Best quality vocoder (requires 40K or 48K)
EMBEDDER = "contentvec"  # Audio embedding model


# =============================================================================
# STEP CACHING - Skip completed steps
# =============================================================================

def step1_completed(model_name: str) -> bool:
    """Check if dataset already populated."""
    from ultimate_rvc.core.common import TRAINING_AUDIO_DIR
    dataset_path = TRAINING_AUDIO_DIR / model_name
    return dataset_path.exists() and any(dataset_path.iterdir())


def step2_completed(model_name: str) -> bool:
    """Check if preprocessing already done."""
    from ultimate_rvc.core.common import TRAINING_MODELS_DIR
    model_path = TRAINING_MODELS_DIR / model_name
    sliced = model_path / "sliced_audios"
    sliced_16k = model_path / "sliced_audios_16k"
    return (sliced.exists() and any(sliced.iterdir()) and
            sliced_16k.exists() and any(sliced_16k.iterdir()))


def step3_completed(model_name: str, f0_method: str, embedder: str) -> bool:
    """Check if feature extraction already done."""
    from ultimate_rvc.core.common import TRAINING_MODELS_DIR
    model_path = TRAINING_MODELS_DIR / model_name
    f0_dir = model_path / f"f0_{f0_method}"
    embed_dir = model_path / f"{embedder}_extracted"
    return (f0_dir.exists() and any(f0_dir.iterdir()) and
            embed_dir.exists() and any(embed_dir.iterdir()))


# =============================================================================
# VALIDATION
# =============================================================================

def validate_config(audio_dir: Path) -> dict:
    """
    Validate training configuration and count audio files.

    Returns:
        dict with validation results including file count and duration.
    """
    results = {
        "valid": True,
        "errors": [],
        "warnings": [],
        "file_count": 0,
        "total_duration_minutes": 0.0,
        "audio_files": [],
    }

    # Check audio directory exists
    if not audio_dir.exists():
        results["valid"] = False
        results["errors"].append(f"Audio directory not found: {audio_dir}")
        return results

    if not audio_dir.is_dir():
        results["valid"] = False
        results["errors"].append(f"Path is not a directory: {audio_dir}")
        return results

    # Find audio files
    extensions = ("*.wav", "*.mp3", "*.flac", "*.ogg")
    audio_files = []
    for ext in extensions:
        audio_files.extend(audio_dir.glob(ext))

    results["file_count"] = len(audio_files)
    results["audio_files"] = [str(f) for f in audio_files]

    if len(audio_files) == 0:
        results["valid"] = False
        results["errors"].append(f"No audio files found in {audio_dir}")
        return results

    # Calculate total duration
    try:
        import soundfile as sf
        total_duration = 0.0
        for f in audio_files:
            try:
                info = sf.info(str(f))
                total_duration += info.duration
            except Exception:
                pass
        results["total_duration_minutes"] = round(total_duration / 60, 2)
    except ImportError:
        results["warnings"].append("soundfile not installed - cannot calculate duration")

    # Quality warnings
    if results["total_duration_minutes"] > 0:
        if results["total_duration_minutes"] < 10:
            results["warnings"].append(
                f"Only {results['total_duration_minutes']} minutes of audio. "
                "10-30 minutes recommended for good quality."
            )
        elif results["total_duration_minutes"] > 120:
            results["warnings"].append(
                f"{results['total_duration_minutes']} minutes is a lot of audio. "
                "Consider using 30-60 minutes of the cleanest samples."
            )

    return results


def print_config(epochs: int, batch_size: int, validation: dict):
    """Print training configuration summary."""
    print("\n" + "=" * 60)
    print("SALTZPYRE VOICE MODEL TRAINING")
    print("=" * 60)
    print(f"Model name:     {MODEL_NAME}")
    print(f"Audio source:   {AUDIO_DIR}")
    print(f"Audio files:    {validation['file_count']}")
    if validation['total_duration_minutes'] > 0:
        print(f"Total duration: {validation['total_duration_minutes']} minutes")
    print("-" * 60)
    print(f"Epochs:         {epochs}")
    print(f"Batch size:     {batch_size}")
    print(f"F0 method:      {F0_METHOD}")
    print(f"Vocoder:        {VOCODER}")
    print(f"Save interval:  {SAVE_INTERVAL}")
    print("=" * 60)

    # Print any warnings
    for warning in validation.get("warnings", []):
        print(f"\nWARNING: {warning}")


# =============================================================================
# TRAINING PIPELINE
# =============================================================================

def run_training_pipeline(epochs: int, batch_size: int, audio_files: list[str], force_steps: list[str] | None = None):
    """
    Execute the full training pipeline using Ultimate-RVC.

    Steps:
        1. Populate dataset - Copy audio files
        2. Preprocess - Normalize, split, resample
        3. Extract features - F0 pitch and embeddings
        4. Train - Neural network training

    Args:
        epochs: Number of training epochs
        batch_size: Training batch size
        audio_files: List of audio file paths
        force_steps: List of steps to force re-run ("populate", "preprocess", "extract", or "all")
    """
    force_steps = force_steps or []
    force_all = "all" in force_steps

    # Import Ultimate-RVC modules
    from ultimate_rvc.core.train.prepare import populate_dataset, preprocess_dataset
    from ultimate_rvc.core.train.extract import extract_features
    from ultimate_rvc.core.train.train import run_training
    from ultimate_rvc.core.common import TRAINING_AUDIO_DIR
    from ultimate_rvc.typing_extra import (
        TrainingSampleRate,
        AudioSplitMethod,
        AudioNormalizationMode,
        F0Method,
        EmbedderModel,
        Vocoder,
        PretrainedType,
        DeviceType,
        IndexAlgorithm,
    )

    # Map configuration to enums
    sample_rate_enum = TrainingSampleRate.HZ_32K  # 40K for REFINE_GAN compatibility
    f0_method_enum = F0Method.RMVPE
    vocoder_enum = Vocoder.REFINE_GAN

    # Step 1: Populate dataset
    print("\n" + "-" * 60)
    skip_step1 = not force_all and "populate" not in force_steps and step1_completed(MODEL_NAME)
    if skip_step1:
        print("[Step 1/4] Dataset already exists - SKIPPING")
        print("-" * 60)
        dataset_path = TRAINING_AUDIO_DIR / MODEL_NAME
        print(f"Using existing dataset at: {dataset_path}")
    else:
        print("[Step 1/4] Creating dataset...")
        print("-" * 60)
        print(f"Copying {len(audio_files)} audio files...")
        dataset_path = populate_dataset(
            name=MODEL_NAME,
            audio_files=audio_files,
        )
        print(f"Dataset created at: {dataset_path}")

    # Step 2: Preprocess dataset
    print("\n" + "-" * 60)
    skip_step2 = not force_all and "preprocess" not in force_steps and step2_completed(MODEL_NAME)
    if skip_step2:
        print("[Step 2/4] Preprocessing already done - SKIPPING")
        print("-" * 60)
        print("Using existing preprocessed audio.")
    else:
        print("[Step 2/4] Preprocessing dataset...")
        print("-" * 60)
        print("Normalizing, splitting, and resampling audio...")
        preprocess_dataset(
            model_name=MODEL_NAME,
            dataset=dataset_path,
            sample_rate=sample_rate_enum,
            normalization_mode=AudioNormalizationMode.POST,
            filter_audio=True,
            clean_audio=True,  # Remove background noise
            split_method=AudioSplitMethod.AUTOMATIC,
            chunk_len=3.0,
            overlap_len=0.3,
        )
        print("Preprocessing complete!")

    # Step 3: Extract features
    print("\n" + "-" * 60)
    skip_step3 = not force_all and "extract" not in force_steps and step3_completed(MODEL_NAME, "rmvpe", "contentvec")
    if skip_step3:
        print("[Step 3/4] Features already extracted - SKIPPING")
        print("-" * 60)
        print("Using existing feature data.")
    else:
        print("[Step 3/4] Extracting features...")
        print("-" * 60)
        print(f"F0 method: {F0_METHOD}")
        print(f"Embedder: {EMBEDDER}")
        extract_features(
            model_name=MODEL_NAME,
            f0_method=f0_method_enum,
            embedder_model=EmbedderModel.CONTENTVEC,
            include_mutes=2,
            hardware_acceleration=DeviceType.AUTOMATIC,
        )
        print("Feature extraction complete!")

    # Step 4: Train model
    print("\n" + "-" * 60)
    print("[Step 4/4] Training model...")
    print("-" * 60)
    print(f"Epochs: {epochs}")
    print(f"Batch size: {batch_size}")
    print(f"Vocoder: {VOCODER}")
    print("\nTraining started... This will take a while.")
    print("Progress will be shown below.\n")

    result = run_training(
        model_name=MODEL_NAME,
        num_epochs=epochs,
        batch_size=batch_size,
        detect_overtraining=False,
        overtraining_threshold=50,
        vocoder=vocoder_enum,
        index_algorithm=IndexAlgorithm.AUTO,
        pretrained_type=PretrainedType.DEFAULT,
        save_interval=SAVE_INTERVAL,
        save_all_checkpoints=False,
        save_all_weights=False,
        hardware_acceleration=DeviceType.AUTOMATIC,
        upload_model=True,
        upload_name=MODEL_NAME,
    )

    return result


# =============================================================================
# MAIN ENTRY POINT
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Train Saltzpyre voice model",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/train_saltzpyre.py                  # Skip completed steps, train
  python scripts/train_saltzpyre.py --dry-run        # Validate config only
  python scripts/train_saltzpyre.py --epochs 100     # Train for 100 epochs
  python scripts/train_saltzpyre.py --batch-size 4   # Lower batch size (less VRAM)
  python scripts/train_saltzpyre.py --force          # Re-run all steps from scratch
  python scripts/train_saltzpyre.py --force extract  # Force only feature extraction
  python scripts/train_saltzpyre.py -f preprocess extract  # Force steps 2 & 3

After training, test with:
  python scripts/convert_file.py --model Saltzpyre_v5 --input test.wav
        """,
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate configuration without starting training",
    )
    parser.add_argument(
        "--epochs", "-e",
        type=int,
        default=DEFAULT_EPOCHS,
        help=f"Number of training epochs (default: {DEFAULT_EPOCHS})",
    )
    parser.add_argument(
        "--batch-size", "-b",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"Training batch size (default: {DEFAULT_BATCH_SIZE})",
    )
    parser.add_argument(
        "--force", "-f",
        nargs="*",
        choices=["all", "populate", "preprocess", "extract"],
        default=None,
        help="Force re-run specific steps (default: skip if already done). "
             "Use 'all' to re-run everything, or specify individual steps.",
    )

    args = parser.parse_args()

    # Handle --force with no arguments (means force all)
    if args.force is not None and len(args.force) == 0:
        args.force = ["all"]

    # Validate configuration
    audio_dir = AUDIO_DIR
    validation = validate_config(audio_dir)

    # Print configuration
    print_config(args.epochs, args.batch_size, validation)

    # Check for errors
    if not validation["valid"]:
        print("\nERROR: Configuration validation failed!")
        for error in validation["errors"]:
            print(f"  - {error}")
        sys.exit(1)

    # Dry run - just validate and exit
    if args.dry_run:
        print("\n" + "=" * 60)
        print("DRY RUN - Configuration validated successfully!")
        print("=" * 60)
        print(f"\nReady to train with {validation['file_count']} audio files.")
        print(f"Run without --dry-run to start training.")
        sys.exit(0)

    # Run training
    print("\n" + "=" * 60)
    print("STARTING TRAINING PIPELINE")
    print("=" * 60)

    try:
        result = run_training_pipeline(
            epochs=args.epochs,
            batch_size=args.batch_size,
            audio_files=validation["audio_files"],
            force_steps=args.force,
        )

        if result:
            model_file, index_file = result
            print("\n" + "=" * 60)
            print("TRAINING COMPLETE!")
            print("=" * 60)
            print(f"Model file: {model_file}")
            print(f"Index file: {index_file}")
            print("\nTo test your model:")
            print(f"  python scripts/convert_file.py --model {MODEL_NAME} --input test.wav")
        else:
            print("\nTraining completed but no model file returned.")
            print("Check Ultimate-RVC output directory for the model.")

    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user.")
        print("You can resume training from checkpoints by running again.")
        sys.exit(130)

    except Exception as e:
        print(f"\n\nERROR during training: {e}")
        print("\nCommon issues:")
        print("  - Out of memory: Try --batch-size 4 or --batch-size 2")
        print("  - Vocoder error: Check sample rate compatibility")
        print("  - Missing files: Verify audio directory path")
        raise


if __name__ == "__main__":
    main()
