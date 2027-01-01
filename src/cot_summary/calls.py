"""Send many model requests, saving each answer as it arrives."""

import asyncio
from collections.abc import Awaitable, Callable

CONCURRENCY = 10  # requests in flight
MAX_FAILURES_IN_A_ROW = 10  # then the endpoint is taken to be down

Request = tuple[str, Callable[[], Awaitable[None]]]  # what it is for, and how to do it


def send_all(requests: list[Request]) -> list[str]:
    """Do every request. Returns what went wrong.

    One bad request does not lose the others, but many in a row stop the rest.
    """
    return asyncio.run(_send_all(requests))


async def _send_all(requests: list[Request]) -> list[str]:
    slots = asyncio.Semaphore(CONCURRENCY)
    failures: list[str] = []
    in_a_row = 0
    finished = 0

    async def send(label: str, request: Callable[[], Awaitable[None]]) -> None:
        nonlocal in_a_row, finished
        async with slots:
            if in_a_row >= MAX_FAILURES_IN_A_ROW:
                return
            try:
                await request()
            except Exception as ex:
                in_a_row += 1
                failures.append(f"{label}: {ex}")
                return
            in_a_row = 0
            finished += 1
            if finished % 50 == 0:
                print(f"{finished}/{len(requests)}")

    await asyncio.gather(*(send(*request) for request in requests))
    return failures
