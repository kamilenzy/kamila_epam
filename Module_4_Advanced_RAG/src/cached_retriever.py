from collections import OrderedDict
from copy import deepcopy

from retriever import Retriever


class CachedRetriever(Retriever):

    def __init__(self, cache_size=128):

        super().__init__()

        if cache_size < 1:
            raise ValueError("Cache size must be positive")

        self.cache_size = cache_size
        self.cache = OrderedDict()

        self.cache_hits = 0
        self.cache_misses = 0
        self.cache_evictions = 0

    def retrieve(self, question, top_k=5):

        if not question.strip():
            raise ValueError("Question cannot be empty")

        if top_k < 1:
            raise ValueError("Top-k must be positive")

        cache_key = (question, top_k)

        # Cache hit
        if cache_key in self.cache:

            self.cache_hits += 1

            self.cache.move_to_end(cache_key)

            return deepcopy(self.cache[cache_key])

        # Cache miss
        self.cache_misses += 1

        results = super().retrieve(
            question,
            top_k=top_k
        )

        self.cache[cache_key] = deepcopy(results)

        self.cache.move_to_end(cache_key)

        # LRU eviction
        if len(self.cache) > self.cache_size:

            self.cache.popitem(last=False)

            self.cache_evictions += 1

        return results

    def clear_cache(self):

        self.cache.clear()

        self.cache_hits = 0
        self.cache_misses = 0
        self.cache_evictions = 0

    def get_cache_statistics(self):

        total = self.cache_hits + self.cache_misses

        return {
            "capacity": self.cache_size,
            "current_size": len(self.cache),
            "hits": self.cache_hits,
            "misses": self.cache_misses,
            "evictions": self.cache_evictions,
            "total_requests": total,
            "hit_rate": (
                self.cache_hits / total
                if total else 0.0
            ),
            "miss_rate": (
                self.cache_misses / total
                if total else 0.0
            )
        }