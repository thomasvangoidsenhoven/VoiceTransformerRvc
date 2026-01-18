#!/usr/bin/env python3
"""
Real-time voice conversion using RVC.

Captures audio from your microphone, converts it using an RVC model,
and plays the converted voice through your speakers in real-time.

Usage:
    python scripts/realtime_convert.py --model models/voice.pth
    python scripts/realtime_convert.py --model models/voice.pth --pitch 5 --list-devices
"""

import argparse
import sys
import signal
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.voice_transformer.realtime import RealtimeConverter


def main():
    parser = argparse.ArgumentParser(
        description="Real-time voice conversion using RVC",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Start real-time conversion with default settings
  python scripts/realtime_convert.py --model models/voice.pth

  # List available audio devices
  python scripts/realtime_convert.py --list-devices

  # Use specific devices and pitch shift
  python scripts/realtime_convert.py --model models/voice.pth --input-device 1 --output-device 2 --pitch 5

  # Lower latency (more CPU intensive)
  python scripts/realtime_convert.py --model models/voice.pth --block-size 512

Controls while running:
  - Press Ctrl+C to stop

Tips:
  - Use headphones to prevent feedback
  - Speak clearly and at consistent volume
  - Adjust --pitch for gender conversion (+12 male→female, -12 female→male)
        """,
    )

    parser.add_argument(
        "--model", "-m",
        type=Path,
        help="Path to the RVC model file (.pth)",
    )
    parser.add_argument(
        "--list-devices", "-l",
        action="store_true",
        help="List available audio devices and exit",
    )
    parser.add_argument(
        "--input-device", "-id",
        type=int,
        default=None,
        help="Input device index (use --list-devices to see options)",
    )
    parser.add_argument(
        "--output-device", "-od",
        type=int,
        default=None,
        help="Output device index (use --list-devices to see options)",
    )
    parser.add_argument(
        "--pitch", "-p",
        type=int,
        default=0,
        help="Pitch shift in semitones (-12 to +12). Default: 0",
    )
    parser.add_argument(
        "--sample-rate", "-sr",
        type=int,
        default=40000,
        help="Audio sample rate (default: 40000)",
    )
    parser.add_argument(
        "--block-size", "-bs",
        type=int,
        default=1024,
        help="Audio block size. Lower = less latency but more CPU. Default: 1024",
    )
    parser.add_argument(
        "--device", "-d",
        default="cuda",
        choices=["cuda", "cpu"],
        help="Processing device (default: cuda)",
    )
    parser.add_argument(
        "--f0-method",
        default="rmvpe",
        choices=["rmvpe", "fcpe", "crepe"],
        help="Pitch extraction method (default: rmvpe)",
    )

    args = parser.parse_args()

    # Initialize converter
    converter = RealtimeConverter(
        device=args.device,
        sample_rate=args.sample_rate,
        block_size=args.block_size,
        f0_method=args.f0_method,
    )

    # List devices and exit
    if args.list_devices:
        print("\nAvailable Audio Devices")
        print("=" * 50)

        devices = converter.list_audio_devices()

        print("\nInput Devices (Microphones):")
        for dev in devices["input"]:
            print(f"  [{dev['index']}] {dev['name']}")
            print(f"      Channels: {dev['channels']}, Sample Rate: {dev['sample_rate']}")

        print("\nOutput Devices (Speakers):")
        for dev in devices["output"]:
            print(f"  [{dev['index']}] {dev['name']}")
            print(f"      Channels: {dev['channels']}, Sample Rate: {dev['sample_rate']}")

        print("\nUsage:")
        print("  --input-device <index>  Select input microphone")
        print("  --output-device <index> Select output speaker")
        print()
        sys.exit(0)

    # Validate model
    if not args.model:
        parser.error("--model is required (unless using --list-devices)")

    if not args.model.exists():
        print(f"Error: Model file not found: {args.model}")
        sys.exit(1)

    # Load model
    print(f"Loading model: {args.model}")
    converter.load_model(args.model)

    # Set up signal handler for clean exit
    def signal_handler(sig, frame):
        print("\nStopping...")
        converter.stop()
        sys.exit(0)

    signal.signal(signal.SIGINT, signal_handler)

    # Print configuration
    print("\n" + "=" * 50)
    print("Real-time Voice Conversion")
    print("=" * 50)
    print(f"Model:       {args.model.name}")
    print(f"Pitch shift: {args.pitch} semitones")
    print(f"Device:      {args.device}")
    print(f"Block size:  {args.block_size}")
    print("=" * 50)
    print("\nPress Ctrl+C to stop\n")

    # Start conversion
    try:
        converter.start(
            input_device=args.input_device,
            output_device=args.output_device,
            pitch_shift=args.pitch,
        )

        # Keep running until interrupted
        while converter.is_running():
            import time
            time.sleep(0.1)

    except KeyboardInterrupt:
        pass
    finally:
        converter.stop()

    print("Goodbye!")


if __name__ == "__main__":
    main()
