"""Small task functions the job tests run inside real worker processes."""

import os
import time


def ok(params, progress):
    progress("halfway")
    return {"value": params["x"] * 2}


def fail(params, progress):
    raise ValueError("bad input")


def crash(params, progress):
    os._exit(7)


def slow(params, progress):
    time.sleep(params.get("seconds", 2.0))
    return {"slept": params.get("seconds", 2.0)}


def hog(params, progress):
    block = bytearray(params["megabytes"] * 1024 * 1024)
    for index in range(0, len(block), 4096):
        block[index] = 1
    time.sleep(10)
    return {"unexpected": True}
