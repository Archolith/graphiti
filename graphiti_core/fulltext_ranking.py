"""
Copyright 2024, Zep Software, Inc.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

# Menhir policy divergence: a seam to record and serve the ranked results of the fulltext (BM25)
# search lanes, so an ingest can be replayed in another database.
#
# BM25 scores come from statistics over the whole fulltext index (document count, field lengths,
# term frequencies), not over the searched group. Documents of other groups, and deleted documents
# the index has not merged away yet, change those statistics. Two databases that hold the same
# group can then rank near-tied hits in a different order, and with a limit they can return a
# different set. The cosine lanes have no such dependency: they compare stored vectors only.

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Protocol

__all__ = [
    'FulltextRanking',
    'active_fulltext_ranking',
    'fulltext_ranking',
    'fulltext_ranking_key',
]


class FulltextRanking(Protocol):
    """Receives and supplies the ranked uuids of the fulltext search lanes.

    `lane` is `node` or `edge`. `key` is a JSON-compatible map that identifies the call: the
    lane, the query, the group ids, the limit and the search filter. The same key can occur more
    than once in a run; the implementation counts the calls per key.
    """

    def ranking(self, lane: str, key: Mapping[str, Any]) -> Sequence[str] | None:
        """Return the uuids to use instead of running the search, best first, or None to run it."""
        ...

    def observed(self, lane: str, key: Mapping[str, Any], uuids: Sequence[str]) -> None:
        """Record the uuids the search returned, best first. Not called for a served ranking."""
        ...

    def unavailable(self, lane: str, key: Mapping[str, Any], missing: Sequence[str]) -> None:
        """Served uuids that are not in the graph. The search returns the others, in order.

        An implementation that cannot accept a partial result raises here.
        """
        ...


_ACTIVE: ContextVar[FulltextRanking | None] = ContextVar('graphiti_fulltext_ranking', default=None)


@contextmanager
def fulltext_ranking(hook: FulltextRanking | None) -> Iterator[FulltextRanking | None]:
    """Bind `hook` for the fulltext lanes of the searches run inside the block."""
    token = _ACTIVE.set(hook)
    try:
        yield hook
    finally:
        _ACTIVE.reset(token)


def active_fulltext_ranking() -> FulltextRanking | None:
    return _ACTIVE.get()


def fulltext_ranking_key(
    lane: str,
    query: str,
    search_filter: Any,
    group_ids: list[str] | None,
    limit: int,
) -> dict[str, Any]:
    """The map that identifies one fulltext lane call. Group ids keep their order."""
    dump = getattr(search_filter, 'model_dump', None)
    return {
        'lane': lane,
        'query': query,
        'group_ids': list(group_ids) if group_ids is not None else None,
        'limit': int(limit),
        'filter': dump(mode='json') if callable(dump) else None,
    }
