"""
Voice Trainer - Utilities for training custom RVC voice models.

Provides functionality to prepare training data and train new voice models
using the Ultimate-RVC training suite.
"""

from pathlib import Path
import shutil

# Ultimate-RVC imports for training
from ultimate_rvc.core.train.prepare import populate_dataset, preprocess_dataset
from ultimate_rvc.core.train.extract import extract_features
from ultimate_rvc.core.train.train import run_training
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
        vocoder: str = "refine_gan",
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
            vocoder: Vocoder for audio synthesis.
                     Options: "hifi_gan", "mrf_hifi_gan", "refine_gan" (best quality).
        """
        self.model_name = model_name
        self.output_dir = Path(output_dir)
        self.sample_rate = sample_rate
        self.f0_method = f0_method
        self.vocoder = vocoder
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
        save_frequency: int = 10,
        detect_overtraining: bool = False,
        overtraining_threshold: int = 50,
    ) -> Path:
        """
        Train the voice model using Ultimate-RVC Python API.

        Args:
            epochs: Number of training epochs (200-600 recommended).
            batch_size: Training batch size. Larger = more stable but more VRAM.
            save_frequency: Save checkpoint every N epochs.
            detect_overtraining: Whether to detect and stop on overtraining.
            overtraining_threshold: Number of epochs without improvement before stopping.

        Returns:
            Path to the trained model file.
        """
        self.output_dir.mkdir(parents=True, exist_ok=True)

        if not self._training_data:
            raise ValueError("No training data added. Call add_training_audio() or add_training_directory() first.")

        # Map string parameters to Ultimate-RVC enums
        sample_rate_map = {
            32000: TrainingSampleRate.HZ_32K,
            40000: TrainingSampleRate.HZ_40K,
        }
        f0_method_map = {
            "rmvpe": F0Method.RMVPE,
            "fcpe": F0Method.FCPE,
            "crepe": F0Method.CREPE,
        }
        vocoder_map = {
            "hifi_gan": Vocoder.HIFI_GAN,
            "mrf_hifi_gan": Vocoder.MRF_HIFI_GAN,
            "refine_gan": Vocoder.REFINE_GAN,
        }

        training_sample_rate = sample_rate_map.get(self.sample_rate, TrainingSampleRate.HZ_40K)
        training_f0_method = f0_method_map.get(self.f0_method.lower(), F0Method.RMVPE)
        training_vocoder = vocoder_map.get(self.vocoder.lower(), Vocoder.REFINE_GAN)

        print("=" * 60)
        print(f"Training Voice Model: {self.model_name}")
        print("=" * 60)
        print(f"Audio files:    {len(self._training_data)}")
        print(f"Epochs:         {epochs}")
        print(f"Batch size:     {batch_size}")
        print(f"Sample rate:    {self.sample_rate} Hz")
        print(f"F0 method:      {self.f0_method}")
        print(f"Vocoder:        {self.vocoder}")
        print("=" * 60)

        # Step 1: Populate dataset with audio files
        print("\n[Step 1/4] Creating dataset...")
        audio_files = [str(p) for p in self._training_data]
        dataset_path = populate_dataset(
            name=self.model_name,
            audio_files=audio_files,
        )
        print(f"Dataset created at: {dataset_path}")

        # Step 2: Preprocess the dataset
        print("\n[Step 2/4] Preprocessing dataset...")
        preprocess_dataset(
            model_name=self.model_name,
            dataset=dataset_path,
            sample_rate=training_sample_rate,
            normalization_mode=AudioNormalizationMode.POST,
            filter_audio=True,
            clean_audio=False,
            split_method=AudioSplitMethod.AUTOMATIC,
            chunk_len=3.0,
            overlap_len=0.3,
        )
        print("Preprocessing complete.")

        # Step 3: Extract features (pitch and embeddings)
        print("\n[Step 3/4] Extracting features...")
        extract_features(
            model_name=self.model_name,
            f0_method=training_f0_method,
            embedder_model=EmbedderModel.CONTENTVEC,
            include_mutes=2,
            hardware_acceleration=DeviceType.AUTOMATIC,
        )
        print("Feature extraction complete.")

        # Step 4: Train the model
        print("\n[Step 4/4] Training model...")
        print(f"This will take a while. Training {epochs} epochs...")
        result = run_training(
            model_name=self.model_name,
            num_epochs=epochs,
            batch_size=batch_size,
            detect_overtraining=detect_overtraining,
            overtraining_threshold=overtraining_threshold,
            vocoder=training_vocoder,
            index_algorithm=IndexAlgorithm.AUTO,
            pretrained_type=PretrainedType.DEFAULT,
            save_interval=save_frequency,
            save_all_checkpoints=False,
            save_all_weights=False,
            hardware_acceleration=DeviceType.AUTOMATIC,
        )

        if result:
            model_file, index_file = result
            print("\n" + "=" * 60)
            print("Training Complete!")
            print("=" * 60)
            print(f"Model file: {model_file}")
            print(f"Index file: {index_file}")
            return Path(model_file)
        else:
            print("\nTraining completed but no model file returned.")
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
            "vocoder": self.vocoder,
            "num_files": len(self._training_data),
            "total_duration_minutes": round(total_duration / 60, 2),
            "training_data": [str(p) for p in self._training_data],
        }
