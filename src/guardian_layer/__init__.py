from . import logger

_logger = logger.get_logger(__name__)


def main() -> None:
    _logger.info("Guardian service started")
    print("Hello from cs-esprit-guardian-layer!")


__all__ = ["logger", "main"]
