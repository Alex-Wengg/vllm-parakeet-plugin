# SPDX-License-Identifier: Apache-2.0
"""Measure end-to-end Parakeet HTTP throughput with a real mono WAV."""

import argparse
import asyncio
import json
import time
from pathlib import Path

import httpx
import numpy as np
import soundfile as sf


async def benchmark(args):
    audio_path = Path(args.audio)
    audio = audio_path.read_bytes()
    metadata = sf.info(audio_path)
    if metadata.frames <= 0 or metadata.channels != 1:
        raise ValueError("Expected a nonempty mono audio file")
    if args.requests < 1 or args.concurrency < 1 or args.warmups < 0:
        raise ValueError("Requests/concurrency must be positive; warmups non-negative")
    limit = asyncio.Semaphore(args.concurrency)
    async with httpx.AsyncClient(timeout=args.timeout) as client:

        async def send():
            async with limit:
                started = time.perf_counter()
                try:
                    response = await client.post(
                        args.url.rstrip("/") + "/v1/audio/transcriptions",
                        data={"model": args.model},
                        files={"file": (audio_path.name, audio, "audio/wav")},
                    )
                    response.raise_for_status()
                    text = response.json()["text"]
                    if not isinstance(text, str):
                        raise ValueError("Transcription response has no string text")
                    return {"seconds": time.perf_counter() - started, "text": text}
                except (httpx.HTTPError, ValueError, KeyError) as error:
                    return {"error": str(error)}

        warmup_started = time.perf_counter()
        for _ in range(args.warmups):
            warmup = await asyncio.gather(*(send() for _ in range(args.concurrency)))
            for result in warmup:
                if "error" in result:
                    raise RuntimeError(f"Warmup failed: {result['error']}")
        warmup_seconds = time.perf_counter() - warmup_started
        started = time.perf_counter()
        records = await asyncio.gather(*(send() for _ in range(args.requests)))
        elapsed = time.perf_counter() - started
    successful = [record for record in records if "seconds" in record]
    latencies = [record["seconds"] for record in successful]
    summary = {
        "scope": "HTTP upload, preprocessing, full decoding; warmups excluded",
        "audio_seconds_per_request": metadata.duration,
        "concurrency": args.concurrency,
        "requests": args.requests,
        "warmup_batches": args.warmups,
        "warmup_seconds": warmup_seconds,
        "completed": len(successful),
        "errors": len(records) - len(successful),
        "wall_seconds": elapsed,
        "rtfx": metadata.duration * len(successful) / elapsed,
        "latency_seconds": dict(
            zip(["p50", "p95", "p99"], np.percentile(latencies, [50, 95, 99]).tolist())
        )
        if latencies
        else None,
        "records": records,
    }
    Path(args.output).write_text(json.dumps(summary, indent=2) + "\n")
    print(
        json.dumps({key: value for key, value in summary.items() if key != "records"})
    )
    if len(successful) != args.requests:
        raise RuntimeError("Some measured transcription requests failed; see output")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--audio", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--requests", type=int, default=128)
    parser.add_argument(
        "--warmups",
        type=int,
        default=3,
        help="Excluded warmup batches at the requested concurrency",
    )
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--output", required=True)
    asyncio.run(benchmark(parser.parse_args()))
