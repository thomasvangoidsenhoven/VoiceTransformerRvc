"""
Real-time Voice Converter - Live microphone voice transformation.

Captures audio from the microphone, processes it through RVC in real-time,
and outputs the converted voice to speakers.
"""

from pathlib import Path
from typing import Optional, Callable
import threading
import queue
import numpy as np


class RealtimeConverter:
    """
    Real-time voice conversion using RVC.

    Captures audio from the microphone, converts it using an RVC model,
    and plays the converted audio through speakers in real-time.
    """

    def __init__(
        self,
        model_path: Optional[str | Path] = None,
        device: str = "cuda",
        sample_rate: int = 40000,
        block_size: int = 1024,
        f0_method: str = "rmvpe",
    ):
        """
        Initialize the real-time converter.

        Args:
            model_path: Path to the RVC model (.pth file).
            device: Device for inference ("cuda" or "cpu").
            sample_rate: Audio sample rate.
            block_size: Audio block size for processing.
                        Smaller = lower latency but more CPU usage.
            f0_method: Pitch extraction method.
        """
        self.model_path = Path(model_path) if model_path else None
        self.device = device
        self.sample_rate = sample_rate
        self.block_size = block_size
        self.f0_method = f0_method

        self._running = False
        self._audio_queue: queue.Queue = queue.Queue()
        self._output_queue: queue.Queue = queue.Queue()
        self._stream = None
        self._converter = None

        # Conversion parameters
        self.pitch_shift = 0
        self.index_rate = 0.75

    def load_model(self, model_path: str | Path) -> None:
        """
        Load an RVC model for real-time conversion.

        Args:
            model_path: Path to the RVC model (.pth file).
        """
        from .converter import VoiceConverter

        self.model_path = Path(model_path)
        self._converter = VoiceConverter(
            model_path=self.model_path,
            device=self.device,
            f0_method=self.f0_method,
        )
        self._converter.load_model(self.model_path)
        print(f"Loaded model for real-time conversion: {self.model_path.name}")

    def list_audio_devices(self) -> dict:
        """
        List available audio input and output devices.

        Returns:
            Dictionary with 'input' and 'output' device lists.
        """
        import sounddevice as sd

        devices = sd.query_devices()
        input_devices = []
        output_devices = []

        for i, device in enumerate(devices):
            device_info = {
                "index": i,
                "name": device["name"],
                "sample_rate": device["default_samplerate"],
            }
            if device["max_input_channels"] > 0:
                device_info["channels"] = device["max_input_channels"]
                input_devices.append(device_info)
            if device["max_output_channels"] > 0:
                device_info["channels"] = device["max_output_channels"]
                output_devices.append(device_info)

        return {"input": input_devices, "output": output_devices}

    def start(
        self,
        input_device: Optional[int] = None,
        output_device: Optional[int] = None,
        pitch_shift: int = 0,
        callback: Optional[Callable[[np.ndarray], None]] = None,
    ) -> None:
        """
        Start real-time voice conversion.

        Args:
            input_device: Input device index (None for default).
            output_device: Output device index (None for default).
            pitch_shift: Pitch shift in semitones.
            callback: Optional callback function called with each processed block.
        """
        import sounddevice as sd

        if self._converter is None:
            raise ValueError("No model loaded. Call load_model() first.")

        self.pitch_shift = pitch_shift
        self._running = True

        # Buffer for accumulating audio
        self._buffer = np.array([], dtype=np.float32)
        self._min_buffer_size = self.sample_rate  # 1 second of audio

        def audio_callback(indata, outdata, frames, time, status):
            if status:
                print(f"Audio status: {status}")

            # Add input to buffer
            self._buffer = np.append(self._buffer, indata[:, 0])

            # Process when we have enough audio
            if len(self._buffer) >= self._min_buffer_size:
                try:
                    # Convert the buffered audio
                    audio_chunk = self._buffer[:self._min_buffer_size]
                    self._buffer = self._buffer[self._min_buffer_size:]

                    # Put in queue for processing thread
                    self._audio_queue.put(audio_chunk)
                except Exception as e:
                    print(f"Processing error: {e}")

            # Get processed audio if available
            try:
                processed = self._output_queue.get_nowait()
                # Pad or truncate to match output size
                if len(processed) >= frames:
                    outdata[:, 0] = processed[:frames]
                else:
                    outdata[:len(processed), 0] = processed
                    outdata[len(processed):, 0] = 0
            except queue.Empty:
                outdata.fill(0)

            if callback:
                callback(outdata[:, 0])

        # Start processing thread
        self._process_thread = threading.Thread(target=self._process_loop)
        self._process_thread.daemon = True
        self._process_thread.start()

        # Start audio stream
        self._stream = sd.Stream(
            samplerate=self.sample_rate,
            blocksize=self.block_size,
            device=(input_device, output_device),
            channels=1,
            dtype=np.float32,
            callback=audio_callback,
        )
        self._stream.start()

        print("Real-time conversion started. Press Ctrl+C to stop.")

    def _process_loop(self):
        """Background thread for audio processing."""
        import tempfile
        import soundfile as sf

        while self._running:
            try:
                audio_chunk = self._audio_queue.get(timeout=0.1)

                # Convert using file-based method (for compatibility)
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_in:
                    sf.write(tmp_in.name, audio_chunk, self.sample_rate)

                    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_out:
                        try:
                            self._converter.convert_file(
                                tmp_in.name,
                                tmp_out.name,
                                pitch_shift=self.pitch_shift,
                            )
                            processed, _ = sf.read(tmp_out.name)
                            self._output_queue.put(processed.astype(np.float32))
                        except Exception as e:
                            print(f"Conversion error: {e}")
                            self._output_queue.put(audio_chunk)

            except queue.Empty:
                continue
            except Exception as e:
                print(f"Processing thread error: {e}")

    def stop(self) -> None:
        """Stop real-time voice conversion."""
        self._running = False

        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None

        print("Real-time conversion stopped.")

    def set_pitch(self, pitch_shift: int) -> None:
        """
        Adjust the pitch shift during conversion.

        Args:
            pitch_shift: Pitch shift in semitones (-12 to +12).
        """
        self.pitch_shift = pitch_shift
        print(f"Pitch shift set to: {pitch_shift} semitones")

    def is_running(self) -> bool:
        """Check if real-time conversion is currently running."""
        return self._running

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit - ensure stream is stopped."""
        self.stop()
