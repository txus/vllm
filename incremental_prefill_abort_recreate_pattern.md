# Incremental KV Cache Prefill: Abort & Recreate Pattern

## Problem
You have a streaming request where tokens arrive in chunks, and you want to prefill the KV cache incrementally. When all tokens have arrived, you want to trigger decoding.

## Solution
Use the **abort-and-recreate pattern**: accumulate incoming tokens in a buffer, and when it's time to start or extend prefill, abort the previous request and create a new one with all accumulated tokens.

---

## Implementation Guide

### Architecture

```
Incoming Token Stream → Token Buffer → Abort Old Request → Create New Request → vLLM Engine
                              ↓
                        Trigger Decoding (when complete)
```

### Key Components

1. **Token Buffer**: Accumulate tokens as they arrive
2. **Request Tracker**: Track current request_id (if any)
3. **Abort Logic**: Abort existing request before creating new one
4. **Trigger Detection**: Detect when all tokens have arrived to finalize request

---

## Code Example (AsyncLLM)

```python
from vllm.v1.engine import AsyncLLM
from vllm.sampling_params import SamplingParams
import asyncio

class IncrementalPrefillHandler:
    def __init__(self, engine: AsyncLLM):
        self.engine = engine
        self.token_buffer = []
        self.current_request_id = None
        self.is_complete = False

    async def add_token_chunk(self, tokens: list[int], is_final: bool = False):
        """
        Add a chunk of tokens to the buffer.

        Args:
            tokens: List of token IDs to add
            is_final: Set to True when this is the last chunk
        """
        self.token_buffer.extend(tokens)
        self.is_complete = is_final

        # Abort previous request if it exists
        if self.current_request_id is not None:
            await self.engine.abort(self.current_request_id)
            print(f"Aborted request {self.current_request_id}")

        # Create new request with accumulated tokens
        self.current_request_id = f"req_{len(self.token_buffer)}"

        # If this is the final chunk, allow generation
        # Otherwise, set max_tokens=0 to only prefill
        max_tokens = 100 if is_final else 0

        sampling_params = SamplingParams(
            max_tokens=max_tokens,
            temperature=0.8,
        )

        # Add request to engine
        # Note: This will start prefilling the KV cache
        await self.engine.add_request(
            request_id=self.current_request_id,
            prompt_token_ids=self.token_buffer.copy(),
            params=sampling_params,
        )

        print(f"Created request {self.current_request_id} with {len(self.token_buffer)} tokens")

        return self.current_request_id

    async def get_outputs(self):
        """
        Get outputs once all tokens have arrived and decoding is triggered.
        """
        if not self.is_complete:
            raise ValueError("Cannot get outputs before all tokens have arrived")

        async for output in self.engine.generate(
            request_id=self.current_request_id,
        ):
            yield output


# Usage Example
async def main():
    engine = AsyncLLM.from_engine_args(engine_args)
    handler = IncrementalPrefillHandler(engine)

    # Simulate streaming tokens arriving in chunks
    chunk1 = [1, 2, 3, 4, 5]
    chunk2 = [6, 7, 8, 9, 10]
    chunk3 = [11, 12, 13, 14, 15]

    # Add chunks as they arrive
    await handler.add_token_chunk(chunk1, is_final=False)
    await asyncio.sleep(0.1)  # Simulate delay

    await handler.add_token_chunk(chunk2, is_final=False)
    await asyncio.sleep(0.1)

    # Final chunk triggers decoding
    request_id = await handler.add_token_chunk(chunk3, is_final=True)

    # Get generated outputs
    async for output in handler.get_outputs():
        print(f"Generated: {output.outputs[0].text}")

asyncio.run(main())
```

---

## Alternative: Simpler Pattern (Wait for All Tokens)

If you can buffer all tokens before starting prefill:

```python
async def simple_incremental_prefill(engine: AsyncLLM, token_stream):
    """
    Buffer all incoming tokens, then submit once for prefill+decode.
    """
    # Buffer all tokens
    all_tokens = []
    async for chunk in token_stream:
        all_tokens.extend(chunk)
        print(f"Buffered {len(chunk)} tokens, total: {len(all_tokens)}")

    # Now submit with chunked prefill enabled
    sampling_params = SamplingParams(max_tokens=100)

    async for output in engine.generate(
        prompt_token_ids=all_tokens,
        sampling_params=sampling_params,
        request_id="final_request",
    ):
        yield output


# Usage
async def main():
    engine = AsyncLLM.from_engine_args(engine_args)

    async def token_stream():
        # Simulate streaming chunks
        yield [1, 2, 3, 4, 5]
        await asyncio.sleep(0.1)
        yield [6, 7, 8, 9, 10]
        await asyncio.sleep(0.1)
        yield [11, 12, 13, 14, 15]

    async for output in simple_incremental_prefill(engine, token_stream()):
        print(f"Output: {output.outputs[0].text}")

asyncio.run(main())
```

---

## Configuration for Chunked Prefill

Enable chunked prefill in your engine config:

```python
from vllm import EngineArgs

engine_args = EngineArgs(
    model="your-model",
    enable_chunked_prefill=True,          # Enable chunked prefill
    long_prefill_token_threshold=1024,    # Process 1024 tokens per step
    max_num_batched_tokens=2048,          # Total batch size
)

engine = AsyncLLM.from_engine_args(engine_args)
```

**How it works:**
- vLLM will automatically break long prefills into chunks
- Each chunk processes up to `long_prefill_token_threshold` tokens
- KV cache is populated incrementally across multiple scheduler steps
- No modification needed to vLLM internals

---

## Trade-offs

### Abort & Recreate Pattern

**Pros:**
- Works with current vLLM without modifications
- Can start prefilling before all tokens arrive
- Can extend the prompt as more tokens come

**Cons:**
- Wastes computation if prefill already started
- Network overhead for abort + recreate calls
- KV cache blocks deallocated and reallocated

### Wait for All Tokens Pattern

**Pros:**
- No wasted computation
- Simpler code
- Let vLLM handle chunking automatically

**Cons:**
- Higher latency (must wait for all tokens)
- Can't start prefill early

---

## Performance Tips

1. **Set `long_prefill_token_threshold` appropriately**:
   - Too low (e.g., 256): Many small steps, high overhead
   - Too high (e.g., 4096): Blocks other requests
   - Recommended: 1024-2048

2. **Use prefix caching** to avoid recomputing shared prefixes:
   ```python
   engine_args = EngineArgs(
       enable_prefix_caching=True,
       cache_salt="unique_session_id",  # Per session
   )
   ```

3. **Monitor metrics**:
   - Time to first token (TTFT)
   - Tokens per second (TPS)
   - KV cache hit rate

4. **Consider batching**:
   - If multiple requests have similar prefixes, they can share KV cache
   - vLLM's scheduler will automatically batch requests

---

## When to Use This Pattern

✅ **Use abort-and-recreate when:**
- Tokens arrive in unpredictable chunks
- You need to start prefilling ASAP
- You can tolerate some wasted computation

✅ **Use wait-for-all-tokens when:**
- You can buffer tokens with acceptable latency
- You want zero wasted computation
- Token arrival is relatively fast

❌ **Don't use this pattern if:**
- You have access to all tokens upfront (just use normal `generate()`)
- Latency is critical and tokens arrive slowly (consider native incremental support)

---

## Next Steps

If this pattern doesn't meet your needs, consider:

1. **Implementing native incremental prefill** in vLLM
   - See `/home/user/vllm_implementation_guide.md`
   - Estimated effort: 6-10 hours

2. **Opening a GitHub issue** to request this feature:
   - Explain your use case
   - Reference this document
   - Ask if the vLLM team has plans for native support

3. **Using a different approach**:
   - Use vLLM's existing chunked prefill with full prompt
   - Pre-tokenize on client side if possible
   - Consider if your use case truly requires incremental arrival

---

## Questions?

- vLLM Docs: https://docs.vllm.ai/
- GitHub Issues: https://github.com/vllm-project/vllm/issues
- Implementation details in: `/home/user/SUMMARY.txt`
