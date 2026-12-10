"""Command line entry point: ``python -m app.main studio`` / ``python -m app.studio``."""
from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path
from typing import Sequence

from app.studio.server import build_server
from app.studio.service import StudioConfig, StudioService


def _env_flag(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m app.main studio",
        description="Run the interactive AI video production studio.",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--home",
        default=os.getenv("STUDIO_HOME", "outputs/studio"),
        help="Directory holding all studio project workspaces.",
    )
    parser.add_argument(
        "--mock-providers",
        action="store_true",
        default=_env_flag("STUDIO_MOCK_PROVIDERS"),
        help="Replace Runway (all models) and image providers with offline mock "
        "stand-ins. Output is labelled MOCK; no provider is contacted.",
    )
    parser.add_argument(
        "--validation-mode",
        choices=("deterministic", "none"),
        default="deterministic",
        help="Per-clip pipeline validation (AI validation is not exposed).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    if args.host not in {"127.0.0.1", "localhost", "::1"}:
        print(
            "WARNING: the studio has no authentication. Binding to "
            f"{args.host} exposes project data and generation controls to "
            "your network."
        )
    service = StudioService(
        StudioConfig(
            home=Path(args.home),
            mock_providers=args.mock_providers,
            validation_mode=(
                None if args.validation_mode == "none" else args.validation_mode
            ),
        )
    )
    if args.mock_providers:
        from app.studio.mock_providers import install_mock_providers

        install_mock_providers()
        print(
            "MOCK PROVIDER MODE: Runway video and image generation is simulated "
            "offline. Nothing is sent to any provider and no charges apply."
        )
    server = build_server(service, args.host, args.port)
    print(f"AI Video Studio running at http://{args.host}:{args.port}/")
    print(f"Project workspaces: {service.store.root}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")
    finally:
        server.shutdown()
        server.server_close()
        service.shutdown(wait=False)


if __name__ == "__main__":
    main()
