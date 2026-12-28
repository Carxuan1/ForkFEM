"""Optional integration example. Install the official Python 'mcp' v1 client first."""

import asyncio
import json
import os
from pathlib import Path
import sys
import tempfile

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def experiment(folder):
    # Use a fresh, dedicated directory because --drive may process any job in this queue.
    config = StdioServerParameters(
        command=sys.executable,
        args=[
            "-B",
            "-m",
            "forkfem",
            "agent",
            "--mcp",
            "--execute",
            "--drive",
            "--root",
            str(folder),
        ],
        env={
            k: os.environ[k]
            for k in ("FORKFEM_POOL", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS")
            if k in os.environ
        },
    )
    async with stdio_client(config) as streams, ClientSession(*streams) as client:
        hello = await client.initialize()
        methods = {item.name for item in (await client.list_tools()).tools}
        print("MCP", hello.protocolVersion, sorted(methods))

        async def call(name, **args):
            result = await client.call_tool(name, arguments=args)
            if result.isError:
                raise RuntimeError(result.content[0].text)
            return result.structuredContent

        async def step(uid):
            work = (await call("work"))["result"]
            if not work or work["id"] != uid or work["status"] != "COMPLETED":
                raise RuntimeError("Resource busy or computation rejected")
            return await call("replay", id=uid)

        start = await call("submit", key="start", steps=160, stride=16)
        initial = await step(start["id"])
        delta = initial["projection_m_s"]
        branches = []
        for key, kick in (("counter", -delta), ("reinforce", delta)):
            row = await call(
                "fork", key=key, parent=start["id"], steps=640, stride=16, kick_m_s=kick
            )
            readback = await step(row["id"])
            if readback["numerics"] != "PASS":
                raise RuntimeError("CPU replay rejected a branch")
            branches.append(row["id"])
        choice = await call("compare", left=branches[0], right=branches[1])
        if choice["selected"] != branches[0] or choice["physics"] != "UNVALIDATED":
            raise RuntimeError("Unexpected bending example result")
        print(json.dumps(choice, indent=2))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        asyncio.run(experiment(Path(tmp) / "trial"))
