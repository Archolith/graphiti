"""Entity-record tolerance tests for 1.0.1.

Replaces the fork half of Menhir installer #6
(`_patch_graphiti_entity_record_group_id`): defensive copying of entity
records, null group_id repair via a neutral process-level resolver hook,
legacy `Z[UTC]` created_at suffix repair, and bounded log-once diagnostics.

Menhir namespace policy is deliberately NOT in the fork; the resolver hook is
neutral and unregistered by default. With no resolver, a null group_id behaves
as upstream 1.0.1 (AttributeError on None.replace): there is no default-group-id
fallback.
"""

import logging
from datetime import UTC, datetime
from typing import Any

import pytest

from graphiti_core import nodes as nodes_mod
from graphiti_core.driver.record_parsers import entity_node_from_record
from graphiti_core.nodes import (
    EntityNode,
    get_entity_node_from_record,
    set_entity_record_group_id_resolver,
)


@pytest.fixture(autouse=True)
def _reset_global_state():
    set_entity_record_group_id_resolver(None)
    nodes_mod._logged_null_group_keys.clear()
    nodes_mod._logged_repaired_timestamp_keys.clear()
    yield
    set_entity_record_group_id_resolver(None)
    nodes_mod._logged_null_group_keys.clear()
    nodes_mod._logged_repaired_timestamp_keys.clear()


def _valid_record(**overrides: Any) -> dict[str, Any]:
    record: dict[str, Any] = {
        'uuid': 'entity-uuid-1',
        'name': 'Entity One',
        'group_id': 'group-a',
        'name_embedding': [0.1, 0.2],
        'created_at': datetime(2026, 1, 1, tzinfo=UTC),
        'summary': 'a summary',
        'attributes': {'uuid': 'entity-uuid-1', 'custom': 'value'},
        'labels': ['Entity'],
    }
    record.update(overrides)
    return record


def _resolve(record: dict[str, Any]) -> EntityNode:
    record.setdefault('attributes', {})
    return get_entity_node_from_record(record)


# --- valid records ---


def test_valid_record_produces_same_node():
    record = _valid_record()
    node = _resolve(record)

    assert node.uuid == 'entity-uuid-1'
    assert node.name == 'Entity One'
    assert node.group_id == 'group-a'
    assert node.summary == 'a summary'
    assert node.labels == ['Entity']
    assert node.attributes == {'custom': 'value'}
    assert node.created_at == datetime(2026, 1, 1, tzinfo=UTC)


# --- defensive copying ---


def test_caller_record_attributes_and_labels_not_mutated():
    attributes = {'uuid': 'entity-uuid-1', 'custom': 'value'}
    labels = ['Entity', 'Entity_groupa']
    record = _valid_record(attributes=attributes, labels=labels)

    node = _resolve(record)

    assert record['attributes'] == {'uuid': 'entity-uuid-1', 'custom': 'value'}
    assert attributes == {'uuid': 'entity-uuid-1', 'custom': 'value'}
    assert labels == ['Entity', 'Entity_groupa']
    # The internal Entity_ prefix label is stripped on the node copy only.
    assert node.labels == ['Entity']


def test_labels_tuple_not_mutated_and_accepted():
    labels = ('Entity',)
    record = _valid_record(labels=labels)
    node = _resolve(record)
    assert labels == ('Entity',)
    assert node.labels == ['Entity']


def test_missing_labels_default_to_empty_list():
    record = _valid_record()
    del record['labels']
    node = _resolve(record)
    assert node.labels == []


# --- null group id without resolver ---


def test_null_group_without_resolver_matches_upstream_101():
    # Upstream 1.0.1 has no default-group-id fallback: the label strip calls
    # None.replace and raises AttributeError.
    record = _valid_record(group_id=None)
    with pytest.raises(AttributeError):
        _resolve(record)


def test_empty_stored_group_id_is_kept_and_skips_resolver():
    calls: list[int] = []

    def resolver(record: Any) -> str | None:
        calls.append(1)
        return 'inferred-group'

    set_entity_record_group_id_resolver(resolver)

    record = _valid_record(group_id='')
    node = _resolve(record)

    assert node.group_id == ''
    assert calls == []


# --- resolver hook ---


def test_resolver_receives_defensive_copies_and_infers_group():
    received: list[Any] = []

    def resolver(record: Any) -> str | None:
        received.append(record)
        # The resolver's authority is return-only: top-level assignment must
        # fail on the read-only mapping.
        with pytest.raises(TypeError):
            record['name'] = 'mutated'
        # Nested mutation (if attempted) may only touch the isolated
        # snapshot, never caller input or the returned node.
        record['attributes']['sneaky'] = 'x'
        record['labels'].append('sneaky')
        return 'inferred-group'

    set_entity_record_group_id_resolver(resolver)

    record = _valid_record(group_id=None)
    node = _resolve(record)

    assert node.group_id == 'inferred-group'
    assert node.name == 'Entity One'
    assert node.attributes == {'custom': 'value'}
    assert node.labels == ['Entity']
    assert len(received) == 1
    assert record['name'] == 'Entity One'
    assert record['attributes'] == {'uuid': 'entity-uuid-1', 'custom': 'value'}
    assert record['labels'] == ['Entity']
    # The resolver's view still carries the copied nested structures.
    assert isinstance(received[0]['attributes'], dict)
    assert isinstance(received[0]['labels'], list)
    # The resolver saw its own isolated snapshot copies. Graphiti strips
    # reserved keys from the working attributes copy before the resolver is
    # invoked, so the snapshot carries only the post-strip attributes.
    assert received[0]['attributes'] == {'custom': 'value', 'sneaky': 'x'}
    assert received[0]['labels'] == ['Entity', 'sneaky']


def test_resolver_called_only_for_null_group():
    calls: list[int] = []

    def resolver(record: Any) -> str | None:
        calls.append(1)
        return 'resolved'

    set_entity_record_group_id_resolver(resolver)

    record = _valid_record()  # group_id is non-None
    node = _resolve(record)
    assert node.group_id == 'group-a'
    assert calls == []

    record = _valid_record(group_id=None)
    node = _resolve(record)
    assert node.group_id == 'resolved'
    assert len(calls) == 1


def test_resolver_reset_restores_upstream_behavior():
    set_entity_record_group_id_resolver(lambda _record: 'inferred-group')
    record = _valid_record(group_id=None)
    node = _resolve(record)
    assert node.group_id == 'inferred-group'

    set_entity_record_group_id_resolver(None)
    record = _valid_record(group_id=None)
    with pytest.raises(AttributeError):
        _resolve(record)


def test_resolver_none_return_falls_back_to_upstream_101():
    set_entity_record_group_id_resolver(lambda _record: None)
    record = _valid_record(group_id=None)
    with pytest.raises(AttributeError):
        _resolve(record)


def test_resolver_empty_string_return_is_authoritative():
    set_entity_record_group_id_resolver(lambda _record: '')
    record = _valid_record(group_id=None)
    node = _resolve(record)
    assert node.group_id == ''


def test_resolver_non_string_return_raises_type_error():
    def resolver(record: Any) -> Any:
        # Deliberately violates the str | None return contract.
        return 42

    set_entity_record_group_id_resolver(resolver)
    record = _valid_record(group_id=None)
    with pytest.raises(TypeError):
        _resolve(record)


def test_resolver_exception_propagates():
    def bad_resolver(record: Any) -> str | None:
        raise RuntimeError('policy bug')

    set_entity_record_group_id_resolver(bad_resolver)
    record = _valid_record(group_id=None)
    with pytest.raises(RuntimeError, match='policy bug'):
        _resolve(record)


def test_set_entity_record_group_id_resolver_rejects_non_callable():
    with pytest.raises(TypeError):
        set_entity_record_group_id_resolver('not-a-resolver')  # type: ignore[arg-type]


# --- Z[UTC] timestamp repair ---


def test_exact_zutc_suffix_repaired_to_aware_datetime():
    record = _valid_record(created_at='2026-01-01T00:00:00Z[UTC]')
    node = _resolve(record)
    assert node.created_at == datetime(2026, 1, 1, tzinfo=UTC)
    assert node.created_at.tzinfo is not None


def test_other_timestamps_retain_existing_handling():
    # datetime objects pass through
    record = _valid_record(created_at=datetime(2025, 6, 1, tzinfo=UTC))
    node = _resolve(record)
    assert node.created_at == datetime(2025, 6, 1, tzinfo=UTC)

    # non-Z[UTC] strings parse via fromisoformat
    record = _valid_record(created_at='2025-06-01T00:00:00+00:00')
    node = _resolve(record)
    assert node.created_at == datetime(2025, 6, 1, tzinfo=UTC)

    # a plain terminal Z is NOT repaired but continues to parse successfully
    # (datetime.fromisoformat supports it) as an aware UTC datetime, with no
    # repaired-timestamp diagnostic
    record = _valid_record(created_at='2025-06-01T00:00:00Z')
    node = _resolve(record)
    assert node.created_at == datetime(2025, 6, 1, tzinfo=UTC)
    assert node.created_at.tzinfo is not None
    assert 'entity-uuid-1' not in nodes_mod._logged_repaired_timestamp_keys


# --- diagnostics ---


def test_diagnostics_log_identity_not_attributes(caplog):
    set_entity_record_group_id_resolver(lambda _record: 'resolved-group')
    with caplog.at_level(logging.WARNING, logger='graphiti_core.nodes'):
        record = _valid_record(group_id=None, created_at='2026-01-01T00:00:00Z[UTC]')
        _resolve(record)

    text = '\n'.join(r.getMessage() for r in caplog.records)
    assert 'entity-uuid-1' in text
    assert 'custom' not in text
    assert 'value' not in text
    assert 'Z[UTC]' in text


def test_diagnostics_dedupe_repeat_keys(caplog):
    set_entity_record_group_id_resolver(lambda _record: 'resolved-group')
    with caplog.at_level(logging.WARNING, logger='graphiti_core.nodes'):
        for _ in range(3):
            _resolve(_valid_record(group_id=None))

    null_logs = [r for r in caplog.records if 'null group_id' in r.getMessage()]
    assert len(null_logs) == 1


def test_diagnostics_bounded_with_eviction(caplog):
    # 600 unique keys legitimately produce 600 first-seen logs while storage
    # stays bounded at exactly 512 via eviction of an arbitrary key
    # (set.pop(), matching current Menhir semantics).
    set_entity_record_group_id_resolver(lambda _record: 'resolved-group')
    with caplog.at_level(logging.WARNING, logger='graphiti_core.nodes'):
        for i in range(600):
            record = _valid_record(group_id=None, uuid=f'u-{i}', name=f'n-{i}')
            _resolve(record)

    assert len(nodes_mod._logged_null_group_keys) == 512
    null_logs = [r for r in caplog.records if 'null group_id' in r.getMessage()]
    assert len(null_logs) == 600

    # set.pop() eviction is arbitrary (matching current Menhir semantics), so
    # derive the retained/evicted probe keys from actual state instead of
    # assuming which key was evicted.
    universe = {f'u-{i}' for i in range(600)}
    retained_key = next(iter(nodes_mod._logged_null_group_keys))
    assert retained_key in nodes_mod._logged_null_group_keys
    evicted_keys = universe - nodes_mod._logged_null_group_keys
    assert evicted_keys
    evicted_key = min(evicted_keys)

    with caplog.at_level(logging.WARNING, logger='graphiti_core.nodes'):
        # Repeating a retained key produces no new log...
        caplog.clear()
        _resolve(_valid_record(group_id=None, uuid=retained_key, name='n-retained'))
        retained_repeat_logs = [r for r in caplog.records if 'null group_id' in r.getMessage()]
        assert retained_repeat_logs == []
        # ...while repeating an evicted key is first-seen again and logs once.
        caplog.clear()
        _resolve(_valid_record(group_id=None, uuid=evicted_key, name='n-evicted'))
        repeat_logs = [r for r in caplog.records if 'null group_id' in r.getMessage()]
        assert len(repeat_logs) == 1
        assert evicted_key in repeat_logs[0].getMessage()
    assert len(nodes_mod._logged_null_group_keys) == 512


# --- driver record parser delegation ---


def test_record_parsers_entity_node_from_record_uses_resolver():
    calls: list[int] = []

    def resolver(record: Any) -> str | None:
        calls.append(1)
        return 'via-record-parsers'

    set_entity_record_group_id_resolver(resolver)
    node = entity_node_from_record(_valid_record(group_id=None))
    assert node.group_id == 'via-record-parsers'
    assert len(calls) == 1


# --- fork hygiene ---


def test_no_menhir_reference_in_fork_source():
    import inspect

    source = inspect.getsource(nodes_mod)
    assert 'menhir' not in source.lower()
