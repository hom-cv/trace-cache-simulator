import asyncio
import json
import sys
from pathlib import Path
from tvclient import TVCacheClient


async def main():
    async with TVCacheClient() as c:
        data = await c.dump_all()
    Path(sys.argv[1], "live-cache-final.json").write_text(
        json.dumps(data, indent=2) + "\n"
    )


asyncio.run(main())
