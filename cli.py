"""Launch the local camera control interface."""
import argparse
import os


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera-host", required=True, help="Camera IP address or host name")
    parser.add_argument("--model-url", default="http://127.0.0.1:8106",
                        help="Base URL of an already running OpenAI-compatible local model server")
    parser.add_argument("--open", action="store_true", help="Open the local interface in a browser")
    args = parser.parse_args()
    os.environ["PTZ_CAMERA_HOST"] = args.camera_host
    os.environ["QWEN_MODEL_URL"] = args.model_url
    import sys
    sys.argv = [sys.argv[0]] + (["--open"] if args.open else [])
    import server
    server.main()


if __name__ == "__main__":
    main()
