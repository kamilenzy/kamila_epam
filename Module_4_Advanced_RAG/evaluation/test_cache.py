import sys
import time

from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(BASE_DIR / "src"))

from cached_retriever import CachedRetriever


def timed_retrieve(retriever, question, top_k=5):

    start = time.perf_counter()

    results = retriever.retrieve(
        question,
        top_k=top_k
    )

    elapsed_ms = (
        time.perf_counter() - start
    ) * 1000

    return results, elapsed_ms


def main():

    retriever = CachedRetriever(cache_size=128)

    # Warm-up outside measurement
    retriever.retrieve(
        "What is academic integrity?",
        top_k=5
    )

    retriever.clear_cache()

    question = "What is an FX grade?"

    first, first_latency = timed_retrieve(
        retriever, question
    )

    second, second_latency = timed_retrieve(
        retriever, question
    )

    first_ids = [
        chunk["chunk_id"]
        for chunk in first
    ]

    second_ids = [
        chunk["chunk_id"]
        for chunk in second
    ]

    assert first_ids == second_ids

    assert first == second

    stats = retriever.get_cache_statistics()

    assert stats["hits"] == 1
    assert stats["misses"] == 1

    # Verify mutation isolation
    second[0]["text"] = "Modified result"

    third = retriever.retrieve(question, top_k=5)

    assert third == first

    # Verify top-k is part of cache key
    retriever.retrieve(question, top_k=3)

    assert retriever.get_cache_statistics()["misses"] == 2

    # Verify LRU eviction
    retriever.cache_size = 2

    retriever.clear_cache()

    retriever.retrieve("What is GPA?", top_k=5)

    retriever.retrieve("What is an FX grade?", top_k=5)

    retriever.retrieve("What is GPA?", top_k=5)

    retriever.retrieve("What is academic leave?", top_k=5)

    assert (
        "What is an FX grade?", 5
    ) not in retriever.cache

    assert (
        "What is GPA?", 5
    ) in retriever.cache

    assert retriever.get_cache_statistics()["evictions"] == 1

    # Verify explicit invalidation
    retriever.clear_cache()

    assert len(retriever.cache) == 0

    assert retriever.get_cache_statistics()["hits"] == 0

    assert retriever.get_cache_statistics()["misses"] == 0

    print("\n" + "=" * 60)
    print("CACHE FUNCTIONAL TEST")
    print("=" * 60)

    print(f"Question: {question}")

    print(f"Cache miss latency: {first_latency:.4f} ms")

    print(f"Cache hit latency: {second_latency:.4f} ms")

    if first_latency > 0:

        reduction = (
            100 * (first_latency - second_latency)
            / first_latency
        )

        print(f"Latency reduction: {reduction:.2f}%")

    print("Retrieved chunk IDs identical: True")
    print("Retrieved content identical: True")
    print("Mutation isolation: PASSED")
    print("Top-k cache key: PASSED")
    print("LRU eviction: PASSED")
    print("Cache invalidation: PASSED")

    print("\nAll cache tests passed!")


if __name__ == "__main__":

    main()