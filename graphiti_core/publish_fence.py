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

Provider-neutral hooks around episode writes.

The caller owns publication policy. Both hooks receive the same session or
transaction as the graph writes. No module-global state is involved.
"""

from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class PublishFence(Protocol):
    """Run checks and statements before and after the graph writes.

    Exceptions propagate out of ``execute_write``. Neo4j rolls back its managed transaction
    and may run the transaction function again after a transient error, so both hooks must
    be idempotent and run again each time. ``FalkorDriver.execute_write`` has no rollback: it
    calls the function with a session that issues separate commands. There a ``before_write``
    exception means nothing is written, but an ``after_write`` exception does not undo the
    writes. Callers needing atomic publication must provide their own coordination and
    recovery on that path.

    - ``before_write``: runs after embeddings are generated and before the first save.
      ``previous_episode_uuids`` are the episodes the call actually retrieved as context.
    - ``after_write``: runs after the last save and after the saved records are applied to
      the caller's edges, on every provider. ``entity_node_uuids`` and ``entity_edge_uuids``
      identify the requested writes, including any skipped stale rows.
    """

    async def before_write(
        self,
        tx: Any,
        *,
        episode_uuid: str,
        previous_episode_uuids: Sequence[str],
    ) -> None: ...

    async def after_write(
        self,
        tx: Any,
        *,
        episode_uuid: str,
        entity_node_uuids: Sequence[str],
        entity_edge_uuids: Sequence[str],
        previous_episode_uuids: Sequence[str],
    ) -> None: ...


def publish_fence_kwargs(
    fence: PublishFence | None,
    episode_uuid: str | None,
    previous_episode_uuids: Sequence[str] | None,
) -> dict[str, Any]:
    """Keyword arguments that thread ``fence`` to a bulk-write call.

    Empty when there is no fence, so the no-fence call keeps the legacy signature.
    """
    if fence is None:
        return {}
    return {
        'publish_fence': fence,
        'fence_episode_uuid': episode_uuid,
        'previous_episode_uuids': list(previous_episode_uuids or []),
    }
