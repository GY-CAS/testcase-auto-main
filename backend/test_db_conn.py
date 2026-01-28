import asyncio
import sys
import os

# Add current directory to sys.path
sys.path.append(os.getcwd())

from app.database.connection import db_manager
from app.core.config import settings
from sqlalchemy import text

async def test_connection():
    print(f"Testing database connection...")
    # Hide password in output
    url = settings.database_url
    if ":" in url and "@" in url:
        safe_url = url.split(":")[0] + ":****@" + url.split("@")[1]
    else:
        safe_url = url
    print(f"URL from settings: {safe_url}")
    
    try:
        await db_manager.initialize()
        print("Initialization successful.")
        
        async with db_manager.get_session() as session:
            print("Session created.")
            result = await session.execute(text("SELECT 1"))
            print(f"Query result: {result.scalar()}")
            
        print("Database connection test passed!")
    except Exception as e:
        print(f"Database connection failed: {e}")
    finally:
        await db_manager.close()

if __name__ == "__main__":
    asyncio.run(test_connection())
