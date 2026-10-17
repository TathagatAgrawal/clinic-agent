"""Request-scoped database session dependency.

Each request gets one session and one transaction. Services never commit; the transaction is
committed here after the route function returns successfully and rolled back on any exception.
The dependency uses ``scope="function"`` so that the commit happens before the response is sent.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Annotated

from fastapi import Depends
from sqlalchemy.orm import Session

from clinic_agent.db.engine import get_session_factory


def get_session() -> Iterator[Session]:
    """Yield a session wrapped in a single transaction.

    Yields:
        A SQLAlchemy session that is committed on success and rolled back on error.

    Raises:
        Exception: Any exception raised by the route is re-raised after rollback.
    """
    session = get_session_factory()()
    try:
        yield session
        session.commit()
    except BaseException:
        session.rollback()
        raise
    finally:
        session.close()


SessionDep = Annotated[Session, Depends(get_session, scope="function")]
