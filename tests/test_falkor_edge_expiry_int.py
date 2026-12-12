"""Menhir #258: exercise stale entity-edge writes on a disposable FalkorDBLite graph."""

from datetime import datetime, timedelta, timezone

import pytest

from graphiti_core.edges import EntityEdge
from graphiti_core.utils.bulk_utils import update_entity_edges_tx


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize('path', ['single', 'bulk', 'update'])
async def test_falkor_stale_save_keeps_expiry(tmp_path, mock_embedder, path):
    pytest.importorskip('redislite')
    from redislite.async_falkordb_client import AsyncFalkorDB

    from graphiti_core.driver.falkordb_driver import FalkorDriver

    db = AsyncFalkorDB(dbfilename=str(tmp_path / 'expiry.rdb'))
    driver = FalkorDriver(falkor_db=db, database='expiry')
    try:
        await driver.execute_query("CREATE (:Entity {uuid:'a'}), (:Entity {uuid:'b'})")
        start = datetime(2026, 1, 1, tzinfo=timezone.utc)
        early, middle, late = (start + timedelta(days=i) for i in (1, 2, 3))
        live = EntityEdge(
            uuid='protected',
            source_node_uuid='a',
            target_node_uuid='b',
            group_id='expiry',
            name='KNOWS',
            fact='Alice knows Bob',
            fact_embedding=[0.1, 0.2],
            created_at=start,
            invalid_at=early,
        )
        # A second row in each bulk write must keep its own live status and planned end.
        control = live.model_copy(update={'uuid': 'control'})
        await driver.entity_edge_ops.save_bulk(driver, [live, control])
        stale = await EntityEdge.get_by_uuid(driver, live.uuid)
        # Reads omit embeddings. Preserve a real vector for each full replacement.
        stale.fact_embedding = live.fact_embedding
        await live.model_copy(update={'expired_at': middle, 'invalid_at': middle}).save(driver)

        expired = await EntityEdge.get_by_uuid(driver, live.uuid)
        assert expired.expired_at == expired.invalid_at == middle

        for expiry, end, expected_expiry, expected_end in [
            (None, None, middle, middle),
            (late, late, middle, middle),
            (early, late, early, middle),
            (None, early, early, early),
        ]:
            incoming = stale.model_copy(
                update={'expired_at': expiry, 'invalid_at': end, 'episodes': ['updated']}
            )
            batch = [incoming, control.model_copy(update={'invalid_at': late})]
            if path == 'single':
                await incoming.save(driver)
            elif path == 'bulk':
                await driver.entity_edge_ops.save_bulk(driver, batch)
            else:
                async with driver.session() as session:
                    await update_entity_edges_tx(session, batch, mock_embedder, driver)

            stored = await EntityEdge.get_by_uuid(driver, live.uuid)
            assert stored.expired_at == expected_expiry
            assert stored.invalid_at == expected_end
            assert stored.episodes == ['updated']
            other = await EntityEdge.get_by_uuid(driver, control.uuid)
            assert other.expired_at is None
            assert other.invalid_at == (early if path == 'single' else late)
    finally:
        await driver.close()
