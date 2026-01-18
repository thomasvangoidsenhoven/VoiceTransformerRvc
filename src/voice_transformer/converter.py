"""
Voice Converter - Wrapper around Ultimate-RVC for voice conversion.

Provides a simple interface for converting audio files to a target voice
using pre-trained RVC models.
"""

from pathlib import Path
from typing import Optional
import numpy as np


class VoiceConverter:
    """
    Voice conversion using RVC (Retrieval-based Voice Conversion).

    This class wraps Ultimate-RVC to provide an easy-to-use interface
    for converting audio files to a target voice.
    """

    def __init__(
        self,
        model_path: Optional[str | Path] = None,
        device: str = "cuda",
        f0_method: str = "rmvpe",
    ):
        """
        Initialize the voice converter.

        Args:
            model_path: Path to the RVC model (.pth file). Can be loaded later.
            device: Device to use for inference ("cuda" or "cpu").
            f0_method: Pitch extraction method. Options: "rmvpe", "fcpe", "crepe".
                       "rmvpe" is recommended for best quality.
        """
        self.model_path = Path(model_path) if model_path else None
        self.device = device
        self.f0_method = f0_method
        self._model = None
        self._rvc = None

    def load_model(self, model_path: str | Path) -> None:
        """
        Load an RVC model for voice conversion.

        Args:
            model_path: Path to the RVC model (.pth file).
        """
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model not found: {self.model_path}")

        # Import here to avoid import errors if ultimate-rvc not installed
        try:
            from ultimate_rvc.core.generate.song_cover import convert_audio
            self._convert_func = convert_audio
        except ImportError:
            # Fallback: try loading with rvc-python if available
            try:
                from rvc_python.infer import RVCInference
                self._rvc = RVCInference(device=self.device)
                self._rvc.load_model(str(self.model_path))
            except ImportError:
                raise ImportError(
                    "Neither ultimate-rvc nor rvc-python is installed. "
                    "Install with: pip install ultimate-rvc[cuda]"
                )

        print(f"Loaded model: {self.model_path.name}")

    def convert_file(
        self,
        input_path: str | Path,
        output_path: str | Path,
        pitch_shift: int = 0,
        index_rate: float = 0.75,
        filter_radius: int = 3,
        rms_mix_rate: float = 0.25,
        protect: float = 0.33,
    ) -> Path:
        """
        Convert an audio file to the target voice.

        Args:
            input_path: Path to the input audio file.
            output_path: Path where the converted audio will be saved.
            pitch_shift: Pitch shift in semitones (-12 to +12).
                         Use +12 for male-to-female, -12 for female-to-male.
            index_rate: Index rate for voice matching (0.0 to 1.0).
                        Higher values = more similar to target voice.
            filter_radius: Median filtering radius for pitch (0-7).
                          Higher values = smoother pitch but less detail.
            rms_mix_rate: Volume envelope mixing rate (0.0 to 1.0).
                          0 = use converted audio's envelope.
                          1 = use original audio's envelope.
            protect: Protect voiceless consonants (0.0 to 0.5).
                     Higher values = less artifacts but less conversion.

        Returns:
            Path to the converted audio file.
        """
        input_path = Path(input_path)
        output_path = Path(output_path)

        if not input_path.exists():
            raise FileNotFoundError(f"Input file not found: {input_path}")

        if self.model_path is None:
            raise ValueError("No model loaded. Call load_model() first.")

        # Ensure output directory exists
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Use rvc-python if available (simpler API)
        if self._rvc is not None:
            self._rvc.infer_file(
                str(input_path),
                str(output_path),
                pitch=pitch_shift,
            )
        else:
            # Use ultimate-rvc CLI or API
            import subprocess
            cmd = [
                "urvc",
                "--input", str(input_path),
                "--output", str(output_path),
                "--model", str(self.model_path),
                "--pitch", str(pitch_shift),
                "--f0-method", self.f0_method,
            ]
            subprocess.run(cmd, check=True)

        print(f"Converted: {input_path.name} -> {output_path.name}")
        return output_path

    def convert_batch(
        self,
        input_dir: str | Path,
        output_dir: str | Path,
        extensions: tuple[str, ...] = (".wav", ".mp3", ".flac", ".ogg"),
        **kwargs,
    ) -> list[Path]:
        """
        Convert all audio files in a directory.

        Args:
            input_dir: Directory containing input audio files.
            output_dir: Directory where converted files will be saved.
            extensions: Tuple of file extensions to process.
            **kwargs: Additional arguments passed to convert_file().

        Returns:
            List of paths to converted audio files.
        """
        input_dir = Path(input_dir)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        converted_files = []
        for ext in extensions:
            for input_file in input_dir.glob(f"*{ext}"):
                output_file = output_dir / f"{input_file.stem}_converted.wav"
                try:
                    self.convert_file(input_file, output_file, **kwargs)
                    converted_files.append(output_file)
                except Exception as e:
                    print(f"Error converting {input_file.name}: {e}")

        return converted_files

    def convert_numpy(
        self,
        audio: np.ndarray,
        sample_rate: int,
        pitch_shift: int = 0,
    ) -> tuple[np.ndarray, int]:
        """
        Convert audio from a numpy array.

        Args:
            audio: Input audio as numpy array.
            sample_rate: Sample rate of the input audio.
            pitch_shift: Pitch shift in semitones.

        Returns:
            Tuple of (converted_audio, sample_rate).
        """
        import tempfile
        import soundfile as sf

        # Write to temp file, convert, read back
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_in:
            sf.write(tmp_in.name, audio, sample_rate)
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_out:
                self.convert_file(tmp_in.name, tmp_out.name, pitch_shift=pitch_shift)
                converted_audio, sr = sf.read(tmp_out.name)
                return converted_audio, sr
