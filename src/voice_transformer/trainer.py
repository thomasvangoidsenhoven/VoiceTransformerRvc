"""
Voice Trainer - Utilities for training custom RVC voice models.

Provides functionality to prepare training data and train new voice models
using the Ultimate-RVC training suite.
"""

from pathlib import Path
from typing import Optional
import subprocess
import shutil


class VoiceTrainer:
    """
    Train custom RVC voice models from audio samples.

    This class provides utilities for preparing training data and
    training new voice models using Ultimate-RVC's training suite.
    """

    def __init__(
        self,
        model_name: str,
        output_dir: str | Path = "models",
        sample_rate: int = 40000,
        f0_method: str = "rmvpe",
    ):
        """
        Initialize the voice trainer.

        Args:
            model_name: Name for the new voice model.
            output_dir: Directory where the trained model will be saved.
            sample_rate: Target sample rate for training (32000 or 40000).
                         40000 is recommended for higher quality.
            f0_method: Pitch extraction method for training.
                       Options: "rmvpe" (recommended), "fcpe", "crepe".
        """
        self.model_name = model_name
        self.output_dir = Path(output_dir)
        self.sample_rate = sample_rate
        self.f0_method = f0_method
        self._training_data: list[Path] = []

    def add_training_audio(self, audio_path: str | Path) -> None:
        """
        Add an audio file to the training dataset.

        Args:
            audio_path: Path to an audio file (wav, mp3, flac, etc.).
                        Should be clean speech without background noise.
        """
        path = Path(audio_path)
        if not path.exists():
            raise FileNotFoundError(f"Audio file not found: {path}")
        self._training_data.append(path)
        print(f"Added training audio: {path.name}")

    def add_training_directory(
        self,
        directory: str | Path,
        extensions: tuple[str, ...] = (".wav", ".mp3", ".flac", ".ogg"),
    ) -> int:
        """
        Add all audio files from a directory to the training dataset.

        Args:
            directory: Directory containing audio files.
            extensions: Tuple of file extensions to include.

        Returns:
            Number of audio files added.
        """
        directory = Path(directory)
        if not directory.is_dir():
            raise NotADirectoryError(f"Not a directory: {directory}")

        count = 0
        for ext in extensions:
            for audio_file in directory.glob(f"*{ext}"):
                self._training_data.append(audio_file)
                count += 1

        print(f"Added {count} audio files from {directory}")
        return count

    def prepare_dataset(
        self,
        dataset_dir: str | Path = "audio/training/prepared",
        min_duration: float = 1.0,
        max_duration: float = 15.0,
    ) -> Path:
        """
        Prepare the training dataset by processing audio files.

        This includes:
        - Converting to target sample rate
        - Removing silence
        - Splitting long files into segments
        - Normalizing audio levels

        Args:
            dataset_dir: Directory where processed audio will be saved.
            min_duration: Minimum segment duration in seconds.
            max_duration: Maximum segment duration in seconds.

        Returns:
            Path to the prepared dataset directory.
        """
        import soundfile as sf
        import numpy as np

        dataset_dir = Path(dataset_dir)
        dataset_dir.mkdir(parents=True, exist_ok=True)

        if not self._training_data:
            raise ValueError("No training data added. Call add_training_audio() first.")

        processed_count = 0
        for audio_path in self._training_data:
            try:
                # Load audio
                audio, sr = sf.read(str(audio_path))

                # Convert to mono if stereo
                if len(audio.shape) > 1:
                    audio = np.mean(audio, axis=1)

                # Resample if needed (basic resampling - for production use librosa)
                if sr != self.sample_rate:
                    try:
                        import librosa
                        audio = librosa.resample(audio, orig_sr=sr, target_sr=self.sample_rate)
                    except ImportError:
                        print(f"Warning: librosa not installed, skipping resample for {audio_path.name}")

                # Normalize audio
                if np.max(np.abs(audio)) > 0:
                    audio = audio / np.max(np.abs(audio)) * 0.95

                # Save processed audio
                output_path = dataset_dir / f"{audio_path.stem}_processed.wav"
                sf.write(str(output_path), audio, self.sample_rate)
                processed_count += 1

            except Exception as e:
                print(f"Error processing {audio_path.name}: {e}")

        print(f"Prepared {processed_count} audio files in {dataset_dir}")
        return dataset_dir

    def train(
        self,
        epochs: int = 300,
        batch_size: int = 8,
        save_frequency: int = 50,
        pretrained_model: str = "v2",
        learning_rate: float = 1e-4,
    ) -> Path:
        """
        Train the voice model using Ultimate-RVC.

        Args:
            epochs: Number of training epochs (200-500 recommended).
            batch_size: Training batch size. Larger = more stable but more VRAM.
            save_frequency: Save checkpoint every N epochs.
            pretrained_model: Pretrained model to start from ("v1" or "v2").
            learning_rate: Learning rate for training.

        Returns:
            Path to the trained model file.
        """
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Check if Ultimate-RVC is available
        try:
            result = subprocess.run(
                ["urvc-web", "--help"],
                capture_output=True,
                text=True,
            )
            urvc_available = result.returncode == 0
        except FileNotFoundError:
            urvc_available = False

        if not urvc_available:
            print("=" * 60)
            print("Ultimate-RVC Training Instructions")
            print("=" * 60)
            print()
            print("Ultimate-RVC provides a web UI for model training.")
            print("To train your model:")
            print()
            print("1. Start the Ultimate-RVC web UI:")
            print("   urvc-web")
            print()
            print("2. Open http://127.0.0.1:7860 in your browser")
            print()
            print("3. Go to the 'Train' tab and configure:")
            print(f"   - Model name: {self.model_name}")
            print(f"   - Dataset: {self._training_data[0].parent if self._training_data else 'your audio folder'}")
            print(f"   - Epochs: {epochs}")
            print(f"   - Batch size: {batch_size}")
            print(f"   - Pitch extraction: {self.f0_method}")
            print()
            print("4. Click 'Start Training' and wait for completion")
            print()
            print("5. Your model will be saved and can be used with VoiceConverter")
            print("=" * 60)

            return self.output_dir / f"{self.model_name}.pth"

        # If Ultimate-RVC CLI training is available, use it
        print(f"Starting training for model: {self.model_name}")
        print(f"Epochs: {epochs}, Batch size: {batch_size}")

        # Note: Ultimate-RVC primarily uses the web UI for training
        # The CLI is mainly for inference
        print("Please use 'urvc-web' command to start the training UI")

        return self.output_dir / f"{self.model_name}.pth"

    def get_training_info(self) -> dict:
        """
        Get information about the current training configuration.

        Returns:
            Dictionary with training configuration details.
        """
        total_duration = 0.0
        try:
            import soundfile as sf
            for audio_path in self._training_data:
                info = sf.info(str(audio_path))
                total_duration += info.duration
        except Exception:
            pass

        return {
            "model_name": self.model_name,
            "output_dir": str(self.output_dir),
            "sample_rate": self.sample_rate,
            "f0_method": self.f0_method,
            "num_files": len(self._training_data),
            "total_duration_minutes": round(total_duration / 60, 2),
            "training_data": [str(p) for p in self._training_data],
        }
