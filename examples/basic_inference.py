"""Basic SpliceLLM inference example.

Usage:
    python examples/basic_inference.py /path/to/huggingface-model "Your prompt here"
"""

import asyncio
import sys

from splicellm import OutOfCoreEngine, MemoryGuard


async def main(model_path: str, prompt: str) -> None:
    # Preflight memory check
    guard = MemoryGuard()
    check = guard.preflight_check(model_path)
    print(f"Memory check: {check.message}")
    if not check.can_load:
        print(f"Suggestion: {check.suggestion}")
        return

    # Load and run
    engine = OutOfCoreEngine()
    print(f"Loading model from {model_path}...")
    await engine.load_model(model_path)
    print(f"Model loaded on {engine.device} ({len(engine.layer_names)} layers)")

    print(f"\nPrompt: {prompt}\nResponse: ", end="", flush=True)
    async for token in engine.generate_stream(prompt):
        print(token, end="", flush=True)
    print()

    await engine.unload_model()


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print(f"Usage: {sys.argv[0]} <model_path> <prompt>")
        sys.exit(1)

    asyncio.run(main(sys.argv[1], sys.argv[2]))
