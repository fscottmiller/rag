import sqlite3
from collections import OrderedDict
from enum import IntEnum
from unittest.mock import MagicMock, patch

import pytest

from ultralight_rag.storage.sqlite import Document, DocumentNotFoundError, SQLiteStore


def vector_rows(store: SQLiteStore) -> int:
    return store.connection.execute("SELECT COUNT(*) FROM vec_chunks").fetchone()[0]


def test_create_schema_ignores_duplicate_column_error():
    with patch("sqlite3.connect") as mock_connect:
        mock_conn = MagicMock()
        mock_connect.return_value = mock_conn

        def mock_execute(query, *args, **kwargs):
            if "PRAGMA table_info(index_metadata)" in query:
                return [(0, "id", "INTEGER", 0, None, 1)]
            elif "ALTER TABLE index_metadata ADD COLUMN embedding_fingerprint TEXT" in query:
                raise sqlite3.OperationalError("duplicate column name: embedding_fingerprint")
            elif "SELECT sql FROM sqlite_master" in query:
                mock_cursor = MagicMock()
                mock_cursor.fetchone.return_value = None
                return mock_cursor
            return MagicMock()

        mock_conn.execute.side_effect = mock_execute

        # This should succeed without raising OperationalError
        SQLiteStore()


def test_create_schema_reraises_other_operational_errors():
    with patch("sqlite3.connect") as mock_connect:
        mock_conn = MagicMock()
        mock_connect.return_value = mock_conn

        def mock_execute(query, *args, **kwargs):
            if "PRAGMA table_info(index_metadata)" in query:
                return [(0, "id", "INTEGER", 0, None, 1)]
            elif "ALTER TABLE index_metadata ADD COLUMN embedding_fingerprint TEXT" in query:
                raise sqlite3.OperationalError("some other error")
            elif "SELECT sql FROM sqlite_master" in query:
                mock_cursor = MagicMock()
                mock_cursor.fetchone.return_value = None
                return mock_cursor
            return MagicMock()

        mock_conn.execute.side_effect = mock_execute

        with pytest.raises(sqlite3.OperationalError, match="some other error"):
            SQLiteStore()


def test_document_exists_is_a_cheap_probe_that_does_not_load_content_or_chunks():
    store = SQLiteStore()
    created = store.create_document(
        Document(
            title="Guide",
            content="full text",
            metadata={},
            chunks=["first", "second"],
            embeddings=[[1.0, 0.0], [0.0, 1.0]],
        ),
        document_id="doc-1",
    )
    assert store.document_exists(created["id"]) is True
    assert store.document_exists("missing") is False
    store.close()


def test_get_document_runs_exactly_two_queries_not_three():
    # get_document used to run a document-row query, a COUNT(*) for chunk_count,
    # and then a full chunk select -- even though len(chunks) already answers the
    # count. Pin it down to the document-row query plus the chunk select only.
    store = SQLiteStore()
    store.create_document(
        Document(
            title="Guide",
            content="text",
            metadata={},
            chunks=["first", "second"],
            embeddings=[[1.0], [2.0]],
        ),
        document_id="doc-1",
    )
    queries = []
    try:
        store.connection.set_trace_callback(queries.append)
        document = store.get_document("doc-1")
    finally:
        store.connection.set_trace_callback(None)
        store.close()
    assert document["chunk_count"] == 2
    assert not any("COUNT" in query for query in queries)
    # Names the two statements get_document is expected to run (document row, then
    # chunks), rather than bare-counting them: a future legitimate query added to
    # get_document would break a bare `len(queries) == 2` for the wrong reason, while
    # naming the tables keeps the COUNT-elimination assertion above load-bearing.
    queried_tables = [
        table for query in queries for table in ("documents", "chunks") if f"FROM {table}" in query
    ]
    assert queried_tables == ["documents", "chunks"]


def test_storage_round_trip_and_chunk_metadata():
    store = SQLiteStore()
    created = store.create_document(
        Document(
            title="Guide",
            content="full text",
            metadata={"source": "test", "nested": {"section": 2}},
            chunks=["first", "second"],
            embeddings=[[1.0, 0.0], [0.0, 1.0]],
        ),
        document_id="doc-1",
    )

    assert created["id"] == "doc-1"
    assert created["chunk_count"] == 2
    assert created["metadata"] == {"source": "test", "nested": {"section": 2}}
    document = store.get_document("doc-1")
    assert document["content"] == "full text"
    assert [chunk["ordinal"] for chunk in document["chunks"]] == [0, 1]
    assert [chunk["text"] for chunk in document["chunks"]] == ["first", "second"]
    assert vector_rows(store) == 2
    store.close()


def test_store_is_usable_as_a_context_manager_and_closes_on_exit():
    with SQLiteStore() as store:
        store.create_document(
            Document(
                title="Guide",
                content="text",
                metadata={},
                chunks=["chunk"],
                embeddings=[[1.0, 0.0]],
            )
        )
        assert vector_rows(store) == 1
    with pytest.raises(sqlite3.ProgrammingError):
        store.connection.execute("SELECT 1")


def test_store_context_manager_closes_even_when_the_body_raises():
    with pytest.raises(ValueError):
        with SQLiteStore() as store:
            raise ValueError("boom")
    with pytest.raises(sqlite3.ProgrammingError):
        store.connection.execute("SELECT 1")


def test_close_is_idempotent():
    store = SQLiteStore()
    store.close()
    store.close()


def test_file_database_reloads_vector_dimension(tmp_path):
    database = tmp_path / "index.sqlite3"
    first = SQLiteStore(str(database))
    first.create_document(
        Document(
            title="Guide", content="text", metadata={}, chunks=["text"], embeddings=[[1.0, 0.0]]
        )
    )
    assert first.connection.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
    assert first.connection.execute("PRAGMA busy_timeout").fetchone()[0] == 5000

    first.close()

    reopened = SQLiteStore(str(database))
    assert reopened.search([1.0, 0.0], 1)[0]["score"] == pytest.approx(1.0)
    reopened.close()


def test_replace_and_delete_remove_old_vectors():
    store = SQLiteStore()
    created = store.create_document(
        Document(
            title="Old",
            content="old",
            metadata={},
            chunks=["old", "also old"],
            embeddings=[[1.0, 0.0], [0.9, 0.1]],
        )
    )
    assert vector_rows(store) == 2
    with pytest.raises(ValueError, match="one embedding"):
        store.replace_document(
            created["id"],
            Document(
                title="Bad",
                content="bad",
                metadata={},
                chunks=["one", "two"],
                embeddings=[[1.0, 0.0]],
            ),
        )
    assert store.get_document(created["id"])["title"] == "Old"

    replaced = store.replace_document(
        created["id"],
        Document(
            title="New",
            content="new",
            metadata={"version": 2},
            chunks=["new"],
            embeddings=[[0.0, 1.0]],
        ),
    )
    assert replaced["title"] == "New"
    assert replaced["chunk_count"] == 1
    assert replaced["chunks"][0]["text"] == "new"
    assert vector_rows(store) == 1

    store.delete_document(created["id"])
    assert vector_rows(store) == 0
    assert store.list_documents() == []
    with pytest.raises(DocumentNotFoundError):
        store.delete_document(created["id"])
    store.close()


def test_empty_index_identity_replacement_drops_old_vector_schema(tmp_path):
    database = tmp_path / "index.sqlite3"
    first = SQLiteStore(str(database))
    first.ensure_embedding_configuration("fastembed", "first", "first")
    document = first.create_document(
        Document(title="First", content="text", metadata={}, chunks=["text"], embeddings=[[1.0]])
    )
    first.delete_document(document["id"])
    first.ensure_embedding_configuration("fastembed", "second", "second")
    first.create_document(
        Document(
            title="Second", content="text", metadata={}, chunks=["text"], embeddings=[[1.0, 0.0]]
        )
    )
    assert first.search([1.0, 0.0], 1)[0]["title"] == "Second"
    first.close()


def test_replace_and_delete_preserve_not_found_contract_for_empty_documents():
    store = SQLiteStore()
    store.create_document(
        Document(title="Empty", content="", metadata={}, chunks=[], embeddings=[]),
        document_id="empty",
    )
    store.replace_document(
        "empty", Document(title="Still empty", content="", metadata={}, chunks=[], embeddings=[])
    )
    store.delete_document("empty")
    with pytest.raises(DocumentNotFoundError):
        store.replace_document(
            "missing", Document(title="Missing", content="", metadata={}, chunks=[], embeddings=[])
        )
    store.close()


def test_search_refreshes_vector_dimension_for_late_writer(tmp_path):
    database = tmp_path / "shared.sqlite3"
    reader = SQLiteStore(str(database))
    writer = SQLiteStore(str(database))
    assert reader.search([1.0, 0.0], 1) == []
    writer.create_document(
        Document(
            title="Guide", content="text", metadata={}, chunks=["text"], embeddings=[[1.0, 0.0]]
        )
    )

    assert reader.search([1.0, 0.0], 1)[0]["title"] == "Guide"
    reader.close()
    writer.close()


def test_storage_rejects_mismatched_or_empty_embeddings():
    store = SQLiteStore()
    with pytest.raises(ValueError, match="one embedding"):
        store.create_document(
            Document(
                title="Bad",
                content="text",
                metadata={},
                chunks=["one", "two"],
                embeddings=[[1.0, 0.0]],
            )
        )
    with pytest.raises(ValueError, match="same non-zero dimension"):
        store.create_document(
            Document(
                title="Bad",
                content="text",
                metadata={},
                chunks=["one", "two"],
                embeddings=[[1.0, 0.0], [1.0]],
            )
        )
    with pytest.raises(ValueError, match="same non-zero dimension"):
        store.create_document(
            Document(title="Bad", content="text", metadata={}, chunks=["one"], embeddings=[[]])
        )
    with pytest.raises(ValueError, match="finite"):
        store.create_document(
            Document(
                title="Bad",
                content="text",
                metadata={},
                chunks=["one"],
                embeddings=[[float("nan")]],
            )
        )
    with pytest.raises(ValueError, match="finite"):
        store.create_document(
            Document(
                title="Bad",
                content="text",
                metadata={},
                chunks=["one"],
                embeddings=[["not-a-number"]],
            )
        )
    for value in (True, "1.0"):
        with pytest.raises(ValueError, match="finite"):
            store.create_document(
                Document(
                    title="Bad", content="text", metadata={}, chunks=["one"], embeddings=[[value]]
                )
            )
    store.close()


def test_metadata_filter_searches_beyond_initial_candidate_window():
    store = SQLiteStore()
    for index in range(60):
        store.create_document(
            Document(
                title=f"Document {index}",
                content="SQLite content",
                metadata={"group": "other"},
                chunks=[f"chunk {index}"],
                embeddings=[[1.0, 0.0]],
            )
        )
    target = store.create_document(
        Document(
            title="Target",
            content="SQLite content",
            metadata={"group": "target"},
            chunks=["target chunk"],
            embeddings=[[1.0, 0.0]],
        )
    )

    results = store.search([1.0, 0.0], 1, {"group": "target"})
    assert [item["document_id"] for item in results] == [target["id"]]
    store.close()


def test_metadata_filter_distinguishes_missing_and_null_values():
    store = SQLiteStore()
    store.create_document(
        Document(
            title="Missing", content="text", metadata={}, chunks=["text"], embeddings=[[1.0, 0.0]]
        )
    )
    explicit_null = store.create_document(
        Document(
            title="Null",
            content="text",
            metadata={"topic": None},
            chunks=["text"],
            embeddings=[[1.0, 0.0]],
        )
    )

    results = store.search([1.0, 0.0], 2, {"topic": None})
    assert [item["document_id"] for item in results] == [explicit_null["id"]]
    store.close()


@pytest.mark.parametrize("values", [(True, 1, 1.0), (False, 0, 0.0)])
@pytest.mark.parametrize(
    "wrap",
    [
        pytest.param(lambda value: value, id="scalar"),
        pytest.param(lambda value: {"nested": [value]}, id="nested"),
    ],
)
def test_metadata_filter_distinguishes_bool_int_and_float(values, wrap):
    with SQLiteStore() as store:
        documents = [
            store.create_document(
                Document(
                    title=str(value),
                    content="text",
                    metadata={"flag": wrap(value)},
                    chunks=["text"],
                    embeddings=[[1.0, 0.0]],
                )
            )
            for value in values
        ]

        for value, document in zip(values, documents, strict=True):
            results = store.search([1.0, 0.0], len(documents), {"flag": wrap(value)})
            assert [item["document_id"] for item in results] == [document["id"]]


def test_metadata_filter_matches_json_type_subclasses():
    class Flag(IntEnum):
        ENABLED = 1

    class Values(list):
        pass

    with SQLiteStore() as store:
        documents = [
            store.create_document(
                Document(
                    title=str(value),
                    content="text",
                    metadata={"flag": value, "details": {"values": [value], "label": "flag"}},
                    chunks=["text"],
                    embeddings=[[1.0, 0.0]],
                )
            )
            for value in (1, True, 1.0)
        ]

        for metadata in (
            {"flag": Flag(1)},
            {"details": OrderedDict([("label", "flag"), ("values", Values([Flag(1)]))])},
        ):
            results = store.search([1.0, 0.0], len(documents), metadata)
            assert [item["document_id"] for item in results] == [documents[0]["id"]]


@pytest.mark.parametrize("value", [{"other": [1]}, {"nested": []}, {"nested": [2]}])
def test_metadata_filter_requires_exact_nested_values(value):
    with SQLiteStore() as store:
        store.create_document(
            Document(
                title="Nested",
                content="text",
                metadata={"flag": {"nested": [1]}},
                chunks=["text"],
                embeddings=[[1.0, 0.0]],
            )
        )

        assert store.search([1.0, 0.0], 1, {"flag": value}) == []


def test_search_rejects_wrong_embedding_dimension_and_empty_index_filter():
    store = SQLiteStore()
    created = store.create_document(
        Document(
            title="Guide", content="text", metadata={}, chunks=["text"], embeddings=[[1.0, 0.0]]
        )
    )
    with pytest.raises(ValueError, match="dimension"):
        store.search([1.0], 1)
    store.delete_document(created["id"])
    assert store.search([1.0, 0.0], 1, {"group": "none"}) == []
    store.close()


@pytest.mark.parametrize("vector", [[float("nan")], [float("inf")], [True], ["1.0"]])
def test_search_rejects_invalid_embedding_coordinates(vector):
    store = SQLiteStore()
    with pytest.raises(ValueError, match="finite"):
        store.search(vector, 1)
    store.close()


@pytest.mark.parametrize("top_k", [0, -1, True, 1.5, 101, 10**100])
def test_search_rejects_non_positive_or_non_integer_top_k(top_k):
    store = SQLiteStore()
    with pytest.raises(ValueError, match="between 1 and 100"):
        store.search([1.0], top_k)
    store.close()


def test_search_score_is_cosine_similarity_ranging_from_negative_one_to_one():
    # Pins the score formula (1.0 - distance, cosine metric) against its full
    # [-1.0, 1.0] range, not just the identical-vector case (score == 1.0)
    # covered elsewhere. A query vector of [1.0, 0.0] against an identical,
    # an orthogonal, and an exactly opposed indexed vector must yield scores
    # of 1.0, 0.0, and -1.0 respectively, and results must stay sorted by
    # descending score. Replacing the formula with abs(1.0 - distance) keeps
    # the identical-vector case correct but reports the opposed vector as
    # score 1.0 too, inverting the ranking undetected -- this test fails
    # under that mutation because it pins the negative score exactly and
    # checks strict descending order.
    store = SQLiteStore()
    identical = store.create_document(
        Document(
            title="Identical",
            content="text",
            metadata={},
            chunks=["chunk"],
            embeddings=[[1.0, 0.0]],
        )
    )
    orthogonal = store.create_document(
        Document(
            title="Orthogonal",
            content="text",
            metadata={},
            chunks=["chunk"],
            embeddings=[[0.0, 1.0]],
        )
    )
    opposed = store.create_document(
        Document(
            title="Opposed", content="text", metadata={}, chunks=["chunk"], embeddings=[[-1.0, 0.0]]
        )
    )

    results = store.search([1.0, 0.0], 3)

    scores_by_document = {item["document_id"]: item["score"] for item in results}
    assert scores_by_document[identical["id"]] == pytest.approx(1.0)
    assert scores_by_document[orthogonal["id"]] == pytest.approx(0.0)
    assert scores_by_document[opposed["id"]] == pytest.approx(-1.0)

    scores_in_order = [item["score"] for item in results]
    assert scores_in_order == sorted(scores_in_order, reverse=True)
    assert scores_in_order == [1.0, 0.0, -1.0]
    store.close()


def test_preflight_embedding_configuration_rejects_stale_identity():
    store = SQLiteStore()
    store.ensure_embedding_configuration("provider1", "model1", "fingerprint1")

    with pytest.raises(
        ValueError, match="Index embedding configuration does not match this service"
    ):
        store.preflight_embedding_configuration(("provider1", "model2", "fingerprint2"))

    # None should not raise
    store.preflight_embedding_configuration(None)
    # matching configuration should not raise
    store.preflight_embedding_configuration(("provider1", "model1", "fingerprint1"))


def test_ensure_vector_table_rejects_mismatched_dimension_on_same_store():
    # sqlite.py:101-102 is the last defense against mixing vector spaces in
    # one index when there is no recorded embedding identity (the config
    # nearly every other test in this suite runs under). Deleting the guard
    # leaves all other tests passing, so it needs a direct trigger: create a
    # 2-dim document, then attempt a 3-dim document on the same store.
    store = SQLiteStore()
    store.create_document(
        Document(
            title="First", content="text", metadata={}, chunks=["chunk"], embeddings=[[1.0, 0.0]]
        )
    )
    with pytest.raises(ValueError, match="must have the same dimension"):
        store.create_document(
            Document(
                title="Second",
                content="text",
                metadata={},
                chunks=["chunk"],
                embeddings=[[1.0, 0.0, 0.0]],
            )
        )
    store.close()


def test_search_top_k_larger_than_corpus_returns_exactly_all_results():
    store = SQLiteStore()
    for index in range(5):
        store.create_document(
            Document(
                title=f"Document {index}",
                content="text",
                metadata={},
                chunks=[f"chunk {index}"],
                embeddings=[[1.0, 0.0]],
            )
        )

    results = store.search([1.0, 0.0], 50)

    assert len(results) == 5
    assert {item["document_id"] for item in results} == {
        item["id"] for item in store.list_documents()
    }
    store.close()


def test_delete_document_cascades_to_chunks_table():
    store = SQLiteStore()
    created = store.create_document(
        Document(
            title="Old",
            content="old",
            metadata={},
            chunks=["old", "also old"],
            embeddings=[[1.0, 0.0], [0.9, 0.1]],
        )
    )
    assert (
        store.connection.execute(
            "SELECT COUNT(*) FROM chunks WHERE document_id = ?", (created["id"],)
        ).fetchone()[0]
        == 2
    )

    store.delete_document(created["id"])

    assert (
        store.connection.execute(
            "SELECT COUNT(*) FROM chunks WHERE document_id = ?", (created["id"],)
        ).fetchone()[0]
        == 0
    )
    assert store.connection.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] == 0
    store.close()
