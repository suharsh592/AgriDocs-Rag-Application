"""
Async SQLAlchemy engine + session factory.

Why async?
  FastAPI is async-native. asyncpg is faster than psycopg2 under concurrent
  load because it never blocks the event loop on I/O. SQLAlchemy 2.0's async
  layer wraps asyncpg cleanly.

Why pool_pre_ping?
  On Docker restarts the old connections become stale. pre_ping sends a
  lightweight SELECT 1 before handing a connection out of the pool, so we
  never serve a dead connection to a request.
"""
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy import text

from .config import settings

engine = create_async_engine(
    settings.db_url,
    pool_pre_ping=True,
    echo=False,          # flip to True to log every SQL statement
)

# Factory: each call returns a new AsyncSession bound to the same engine.
# expire_on_commit=False keeps ORM objects usable after a commit.
AsyncSessionLocal = async_sessionmaker(engine, expire_on_commit=False)


async def get_session() -> AsyncSession:
    """FastAPI dependency: yields a session, auto-closes after the request."""
    async with AsyncSessionLocal() as session:
        yield session


async def check_db_health() -> bool:
    """Used by GET /health to verify the DB is reachable."""
    try:
        async with AsyncSessionLocal() as session:
            await session.execute(text("SELECT 1"))
        return True
    except Exception:
        return False
