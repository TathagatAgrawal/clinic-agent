"""structlog configuration shared by application code and third-party stdlib loggers.

Application code logs through ``structlog.get_logger()``; uvicorn, SQLAlchemy and other libraries
log through the standard library. Both are rendered by the same processors: JSON outside of
development and coloured console output in development. Context bound with
``structlog.contextvars`` (such as the request id) appears on every line.
"""

from __future__ import annotations

import logging
import sys

import structlog


def configure_logging(environment: str, level: str = "INFO") -> None:
    """Configure structlog and the standard library root logger.

    Args:
        environment: Deployment environment; ``dev`` selects console rendering, anything else JSON.
        level: Root log level name, for example ``"INFO"``.
    """
    shared_processors: list[structlog.typing.Processor] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        structlog.processors.StackInfoRenderer(),
    ]
    if environment == "dev":
        renderer: structlog.typing.Processor = structlog.dev.ConsoleRenderer()
        final_processors: list[structlog.typing.Processor] = [renderer]
    else:
        final_processors = [
            structlog.processors.format_exc_info,
            structlog.processors.JSONRenderer(),
        ]

    structlog.configure(
        processors=[*shared_processors, structlog.stdlib.ProcessorFormatter.wrap_for_formatter],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        structlog.stdlib.ProcessorFormatter(
            foreign_pre_chain=shared_processors,
            processors=[
                structlog.stdlib.ProcessorFormatter.remove_processors_meta,
                *final_processors,
            ],
        )
    )
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(level.upper())

    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        library_logger = logging.getLogger(name)
        library_logger.handlers = []
        library_logger.propagate = True
    logging.getLogger("sqlalchemy.engine").setLevel(logging.WARNING)
