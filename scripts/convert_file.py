#!/usr/bin/env python3
"""
Convert audio files to a target voice using RVC.

Usage:
    python scripts/convert_file.py --model models/voice.pth --input audio.wav
    python scripts/convert_file.py --model models/voice.pth --input-dir audio/input/ --output-dir audio/output/
"""

import argparse
import sys
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.voice_transformer.converter import VoiceConverter


def main():
    parser = argparse.ArgumentParser(
        description="Convert audio files to a target voice using RVC",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Convert a single file
  python scripts/convert_file.py --model models/voice.pth --input song.wav

  # Convert with pitch adjustment (male to female: +12, female to male: -12)
  python scripts/convert_file.py --model models/voice.pth --input voice.wav --pitch 12

  # Batch convert a directory
  python scripts/convert_file.py --model models/voice.pth --input-dir audio/input/ --output-dir audio/output/

  # Use CPU instead of GPU
  python scripts/convert_file.py --model models/voice.pth --input audio.wav --device cpu
        """,
    )

    parser.add_argument(
        "--model", "-m",
        type=Path,
        required=True,
        help="Path to the RVC model file (.pth)",
    )
    parser.add_argument(
        "--input", "-i",
        type=Path,
        help="Input audio file to convert",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        help="Directory of audio files to convert (batch mode)",
    )
    parser.add_argument(
        "--output", "-o",
        type=Path,
        help="Output file path (default: input_converted.wav)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("audio/output"),
        help="Output directory for batch conversion (default: audio/output/)",
    )
    parser.add_argument(
        "--pitch", "-p",
        type=int,
        default=0,
        help="Pitch shift in semitones (-12 to +12). Default: 0",
    )
    parser.add_argument(
        "--index-rate",
        type=float,
        default=0.75,
        help="Index rate (0.0-1.0). Higher = more like target voice. Default: 0.75",
    )
    parser.add_argument(
        "--filter-radius",
        type=int,
        default=3,
        help="Median filter radius (0-7). Higher = smoother pitch. Default: 3",
    )
    parser.add_argument(
        "--rms-mix",
        type=float,
        default=0.25,
        help="RMS mix rate (0.0-1.0). Volume envelope mixing. Default: 0.25",
    )
    parser.add_argument(
        "--protect",
        type=float,
        default=0.33,
        help="Protect voiceless consonants (0.0-0.5). Default: 0.33",
    )
    parser.add_argument(
        "--device", "-d",
        default="cuda",
        choices=["cuda", "cpu"],
        help="Device for inference (default: cuda)",
    )
    parser.add_argument(
        "--f0-method",
        default="rmvpe",
        choices=["rmvpe", "fcpe", "crepe"],
        help="Pitch extraction method (default: rmvpe)",
    )

    args = parser.parse_args()

    # Validate inputs
    if not args.input and not args.input_dir:
        parser.error("Either --input or --input-dir must be specified")

    if not args.model.exists():
        print(f"Error: Model file not found: {args.model}")
        sys.exit(1)

    # Initialize converter
    print(f"Loading model: {args.model}")
    converter = VoiceConverter(
        device=args.device,
        f0_method=args.f0_method,
    )
    converter.load_model(args.model)

    # Single file conversion
    if args.input:
        if not args.input.exists():
            print(f"Error: Input file not found: {args.input}")
            sys.exit(1)

        output_path = args.output
        if output_path is None:
            output_path = args.input.parent / f"{args.input.stem}_converted.wav"

        print(f"\nConverting: {args.input}")
        print(f"Output: {output_path}")
        print(f"Pitch shift: {args.pitch} semitones")

        result = converter.convert_file(
            input_path=args.input,
            output_path=output_path,
            pitch_shift=args.pitch,
            index_rate=args.index_rate,
            filter_radius=args.filter_radius,
            rms_mix_rate=args.rms_mix,
            protect=args.protect,
        )

        print(f"\nConversion complete: {result}")

    # Batch conversion
    elif args.input_dir:
        if not args.input_dir.is_dir():
            print(f"Error: Input directory not found: {args.input_dir}")
            sys.exit(1)

        print(f"\nBatch converting: {args.input_dir}")
        print(f"Output directory: {args.output_dir}")
        print(f"Pitch shift: {args.pitch} semitones")

        results = converter.convert_batch(
            input_dir=args.input_dir,
            output_dir=args.output_dir,
            pitch_shift=args.pitch,
            index_rate=args.index_rate,
            filter_radius=args.filter_radius,
            rms_mix_rate=args.rms_mix,
            protect=args.protect,
        )

        print(f"\nBatch conversion complete!")
        print(f"Converted {len(results)} files to: {args.output_dir}")


if __name__ == "__main__":
    main()
