"""Test transport. Hold a committed step response so the drill can kill its worker."""
import asyncio

from api.conversation_app import app as production_app


async def app(scope, receive, send):
    is_step = (scope["type"] == "http" and scope["method"] == "POST"
               and scope["path"].endswith("/step"))

    async def before_response(message):
        if is_step and message["type"] == "http.response.start" and message["status"] == 200:
            await asyncio.Event().wait()
        await send(message)

    await production_app(scope, receive, before_response)


if __name__ == "__main__":
    import os
    import sys
    from pathlib import Path

    import uvicorn

    app_name, port, pid_file = sys.argv[1:]
    Path(pid_file).write_text(str(os.getpid()), encoding="ascii")
    uvicorn.run(app_name, host="127.0.0.1", port=int(port), access_log=False)
