#!/usr/bin/env python3
"""
Startup script for the Lattice agent.
Sets up the sandbox (skipping steps already done) and starts the ADK web interface.

Usage:
    python launch.py               # set up if needed, then start the web UI
    python launch.py --refresh     # reinstall skills and reinstall ML packages first
    python launch.py --skip-setup  # start the web UI without touching the sandbox
    python launch.py --port 8080   # serve the web UI on another port
"""
import argparse
import shutil
import subprocess
import sys

from lattice.utils import PROJECT_ROOT, setup_sandbox


def main():
    parser = argparse.ArgumentParser(description="Start the Lattice agent.")
    parser.add_argument("--refresh", action="store_true", help="Reinstall skills and reinstall packages")
    parser.add_argument("--skip-setup", action="store_true", help="Skip sandbox setup")
    parser.add_argument("--port", type=int, default=8000, help="Port for the ADK web interface (default 8000)")
    args = parser.parse_args()

    print("Starting Lattice agent...")

    # Step 1: Setup sandbox
    if args.skip_setup:
        print("\nSkipping sandbox setup.")
    else:
        print("\nSetting up sandbox...")
        try:
            setup_sandbox(refresh=args.refresh)
        except Exception as e:
            print(f"Error setting up sandbox: {e}")
            sys.exit(1)

    # Step 2: Start ADK web interface
    if shutil.which("adk") is None:
        print("\nError: the 'adk' command was not found. Install dependencies with `uv sync`")
        print("and run this script with `uv run python launch.py`.")
        sys.exit(1)

    print(f"\nStarting ADK web interface on http://localhost:{args.port} ...")
    try:
        # Run from the project root so ADK discovers the `lattice` agent package
        # no matter which folder this script was started from.
        subprocess.run(["adk", "web", "--port", str(args.port)], check=True, cwd=PROJECT_ROOT)
    except KeyboardInterrupt:
        print("\nShutting down...")
    except subprocess.CalledProcessError as e:
        print(f"ADK web exited with an error (code {e.returncode})")
        sys.exit(1)


if __name__ == "__main__":
    main()
