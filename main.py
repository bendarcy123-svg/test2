"""Entrypoint for running the Lighter autonomous trading bot."""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys

from lighterbot.config import load_config
from lighterbot.engine import TradingEngine


def _setup_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stdout,
    )
    # Suppress noisy client/execution chatter while keeping trade summaries visible.
    for noisy_logger in (
        "lighterbot.exchange",
        "lighterbot.exchange.api",
        "lighterbot.execution",
        "lighterbot.execution_manager",  # added
    ):
        logging.getLogger(noisy_logger).setLevel(logging.WARNING)


async def _async_main(args) -> None:
    config = load_config()
    engine = TradingEngine(config)
    await engine.run()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Lighter autonomous trading bot.")
    parser.add_argument("--log-level", default="INFO", help="Logging level (default: INFO)")
    args = parser.parse_args()
    _setup_logging(args.log_level)
    try:
        asyncio.run(_async_main(args))
    except KeyboardInterrupt:
        print("Interrupted by user.")


if __name__ == "__main__":
    main()
