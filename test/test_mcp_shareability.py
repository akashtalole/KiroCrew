"""Verdict engine + hazard ledger for stub/share recommendations."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from kiro_crew.mcp_gateway import hazards, shareability
from kiro_crew.mcp_gateway.hashing import ENV_SCRUB_PREFIXES
from kiro_crew.mcp_gateway.shareability import ShareEvidence, Strength, assess


def _codes(verdict: shareability.ShareVerdict) -> set[str]:
    return {r.code for r in verdict.reasons}


class TestRefutationOutranksEverything:
    def test_observed_hazard_beats_a_positive_declaration(self) -> None:
        """A server may declare caller-identity and still be caught misbehaving.

        This ordering is the whole point of the ledger: a declaration is a
        promise, an observed hazard is what actually happened.
        """
        verdict = assess(
            ShareEvidence(
                name="x",
                probe_ok=True,
                capabilities={"experimental": {shareability.CALLER_IDENTITY_CAPABILITY: {}}},
                observed_hazards=(hazards.HAZARD_UNROUTABLE_SERVER_REQUEST,),
            )
        )
        assert verdict.strength is Strength.REFUTED
        assert not verdict.recommend_stub
        assert not verdict.recommend_share
        assert _codes(verdict) == {"observed_hazard"}


class TestDisqualifiers:
    def test_rotating_secret_env_disqualifies_without_a_probe(self) -> None:
        """A config fact stands whether or not the server could be started."""
        verdict = assess(
            ShareEvidence(name="x", probe_ok=False, declared_env_names=("AWS_SECRET_ACCESS_KEY",))
        )
        assert verdict.strength is Strength.DISQUALIFIED
        assert _codes(verdict) == {"rotating_secret_env"}
        assert verdict.reasons[0].detail == "AWS_SECRET_ACCESS_KEY"

    def test_rotating_prefixes_cover_every_pool_key_exclusion(self) -> None:
        """Ratchet: hashing's scrub list is what makes co-tenants disagree.

        If ``hashing`` grows a prefix this module does not know about, a server
        authenticating from that variable would be recommended for sharing
        while the pool key ignores its value — the exact incorrectness this
        disqualifier exists to prevent.
        """
        for prefix in ENV_SCRUB_PREFIXES:
            assert shareability.rotating_secret_env((prefix + "_X",)) == (prefix + "_X",), prefix

    def test_first_party_is_never_recommended(self) -> None:
        verdict = assess(ShareEvidence(name="kirocrew-core", is_first_party=True, probe_ok=True))
        assert verdict.strength is Strength.DISQUALIFIED
        assert _codes(verdict) == {"first_party_session_scoped"}

    def test_non_stdio_is_out_of_scope_not_unsafe(self) -> None:
        verdict = assess(ShareEvidence(name="x", is_stdio=False, probe_ok=True))
        assert _codes(verdict) == {"not_stdio"}

    def test_resources_subscribe_disqualifies(self) -> None:
        verdict = assess(
            ShareEvidence(
                name="x", probe_ok=True, capabilities={"resources": {"subscribe": True}}
            )
        )
        assert verdict.strength is Strength.DISQUALIFIED
        assert verdict.reasons[0].detail == "resources_subscribe"

    def test_subscribe_false_is_an_explicit_no_and_does_not_count(self) -> None:
        """``{"subscribe": false}`` is the server saying it does NOT subscribe."""
        verdict = assess(
            ShareEvidence(
                name="x",
                probe_ok=True,
                has_tools=True,
                capabilities={"resources": {"subscribe": False, "listChanged": True}},
            )
        )
        assert verdict.strength is Strength.NO_OBJECTION

    def test_list_changed_alone_is_not_a_disqualifier(self) -> None:
        """Those notifications are global broadcasts, safe to fan out."""
        verdict = assess(
            ShareEvidence(
                name="x",
                probe_ok=True,
                has_tools=True,
                capabilities={
                    "tools": {"listChanged": True},
                    "prompts": {"listChanged": True},
                    "resources": {"listChanged": True},
                },
            )
        )
        assert verdict.strength is Strength.NO_OBJECTION

    def test_logging_capability_disqualifies(self) -> None:
        verdict = assess(
            ShareEvidence(name="x", probe_ok=True, capabilities={"logging": {}})
        )
        # An empty ``logging: {}`` is falsy, so it does NOT disqualify — the
        # server declared the section without enabling anything.
        assert verdict.strength is Strength.NO_OBJECTION
        verdict = assess(
            ShareEvidence(name="x", probe_ok=True, capabilities={"logging": {"level": "info"}})
        )
        assert verdict.strength is Strength.DISQUALIFIED
        assert verdict.reasons[0].detail == "logging_level"


class TestUnknownVersusNoObjection:
    def test_never_probed_is_unknown_not_recommendable(self) -> None:
        verdict = assess(ShareEvidence(name="x", probe_ok=False))
        assert verdict.strength is Strength.UNKNOWN
        assert not verdict.recommend_stub
        assert _codes(verdict) == {"not_probed"}

    def test_probe_ok_with_no_capabilities_object_is_still_unknown(self) -> None:
        """``capabilities=None`` means we never saw a handshake result."""
        verdict = assess(ShareEvidence(name="x", probe_ok=True, capabilities=None))
        assert verdict.strength is Strength.UNKNOWN


class TestPositiveDeclaration:
    def test_caller_identity_plus_passed_preflight_recommends_both(self) -> None:
        verdict = assess(
            ShareEvidence(
                name="x",
                probe_ok=True,
                has_tools=True,
                capabilities={"experimental": {shareability.CALLER_IDENTITY_CAPABILITY: {}}},
                preflight_ran=True,
            )
        )
        assert verdict.strength is Strength.DECLARED
        assert verdict.recommend_stub and verdict.recommend_share
        assert "declares_caller_identity" in _codes(verdict)
        assert "preflight_passed" in _codes(verdict)

    def test_declaration_without_a_run_preflight_does_not_grant_sharing(self) -> None:
        """A promise nobody has tested is not evidence.

        The whole point of anticipating is that a real session must not be the
        first thing to discover the server was wrong about itself.
        """
        verdict = assess(
            ShareEvidence(
                name="x",
                probe_ok=True,
                has_tools=True,
                capabilities={"experimental": {shareability.CALLER_IDENTITY_CAPABILITY: {}}},
                preflight_ran=None,
            )
        )
        assert verdict.strength is Strength.DECLARED
        assert verdict.recommend_stub is True
        assert verdict.recommend_share is False
        assert "preflight_not_run" in _codes(verdict)

    def test_measurement_beats_the_declaration(self) -> None:
        """Caught answering initialize per-caller outranks advertising support."""
        verdict = assess(
            ShareEvidence(
                name="x",
                probe_ok=True,
                has_tools=True,
                capabilities={"experimental": {shareability.CALLER_IDENTITY_CAPABILITY: {}}},
                preflight_ran=True,
                preflight_caller_sensitive=True,
            )
        )
        assert verdict.strength is Strength.DISQUALIFIED
        assert _codes(verdict) == {"caller_sensitive_initialize"}
        assert not verdict.recommend_stub


class TestNoObjectionSplitsStubFromShare:
    def test_absence_of_evidence_recommends_stub_but_not_share(self) -> None:
        """The load-bearing product decision.

        Stubbing keeps the backend 1:1 with the session — same topology as no
        gateway — and is what unlocks server-authored UI. Sharing is the step
        that introduces co-tenancy. On weak evidence we offer the safe half.
        """
        verdict = assess(ShareEvidence(name="x", probe_ok=True, has_tools=True, capabilities={}))
        assert verdict.strength is Strength.NO_OBJECTION
        assert verdict.recommend_stub is True
        assert verdict.recommend_share is False

    def test_read_only_annotations_are_reported_as_supporting_evidence(self) -> None:
        verdict = assess(
            ShareEvidence(
                name="x",
                probe_ok=True,
                has_tools=True,
                capabilities={},
                protocol_version="2025-06-18",
                tool_annotations=[{"readOnlyHint": True}, {"readOnlyHint": True}],
            )
        )
        assert "all_tools_read_only" in _codes(verdict)

    def test_one_writing_tool_removes_the_read_only_claim(self) -> None:
        verdict = assess(
            ShareEvidence(
                name="x",
                probe_ok=True,
                has_tools=True,
                capabilities={},
                tool_annotations=[{"readOnlyHint": True}, {"readOnlyHint": False}],
            )
        )
        assert "all_tools_read_only" not in _codes(verdict)

    def test_missing_annotations_are_reported_as_unavailable_not_as_writes(self) -> None:
        """An older protocol version cannot send annotations; say so."""
        verdict = assess(
            ShareEvidence(
                name="x",
                probe_ok=True,
                has_tools=True,
                capabilities={},
                protocol_version="2024-11-05",
            )
        )
        codes = _codes(verdict)
        assert "no_tool_annotations" in codes
        assert "all_tools_read_only" not in codes
        detail = next(r.detail for r in verdict.reasons if r.code == "no_tool_annotations")
        assert detail == "2024-11-05"


class TestHazardLedger:
    def test_record_flush_and_reload_round_trip(self, tmp_path) -> None:
        led = hazards.HazardLedger(hazards.ledger_path(tmp_path))
        assert led.record("srv", hazards.HAZARD_UNROUTABLE_SERVER_REQUEST) is True
        assert led.record("srv", hazards.HAZARD_UNROUTABLE_SERVER_REQUEST) is False
        led.flush()

        fresh = hazards.load_ledger(tmp_path)
        assert fresh.codes_for("srv") == (hazards.HAZARD_UNROUTABLE_SERVER_REQUEST,)
        assert fresh.codes_for("other") == ()

    def test_unknown_code_is_refused(self, tmp_path) -> None:
        """The vocabulary is a UI contract; a typo must not disqualify forever."""
        led = hazards.HazardLedger(hazards.ledger_path(tmp_path))
        assert led.record("srv", "made_up") is False
        assert led.codes_for("srv") == ()
        led.flush()
        assert not hazards.ledger_path(tmp_path).exists()

    def test_missing_file_reads_as_no_hazards(self, tmp_path) -> None:
        assert hazards.load_ledger(tmp_path).as_dict() == {}

    def test_corrupt_file_reads_as_no_hazards(self, tmp_path) -> None:
        hazards.ledger_path(tmp_path).write_text("{not json", encoding="utf-8")
        assert hazards.load_ledger(tmp_path).as_dict() == {}

    def test_future_schema_is_ignored_rather_than_guessed(self, tmp_path) -> None:
        hazards.ledger_path(tmp_path).write_text(
            json.dumps({"schema": 99, "servers": {"srv": {"codes": ["whatever"]}}}),
            encoding="utf-8",
        )
        assert hazards.load_ledger(tmp_path).as_dict() == {}

    def test_unknown_codes_are_dropped_on_read(self, tmp_path) -> None:
        hazards.ledger_path(tmp_path).write_text(
            json.dumps(
                {
                    "schema": 1,
                    "servers": {
                        "a": {"codes": ["made_up"], "count": 3},
                        "b": {"codes": [hazards.HAZARD_UNATTRIBUTABLE_NOTIFICATION]},
                    },
                }
            ),
            encoding="utf-8",
        )
        led = hazards.load_ledger(tmp_path)
        assert led.codes_for("a") == ()
        assert led.codes_for("b") == (hazards.HAZARD_UNATTRIBUTABLE_NOTIFICATION,)

    def test_flush_is_a_no_op_when_clean(self, tmp_path) -> None:
        led = hazards.HazardLedger(hazards.ledger_path(tmp_path))
        led.flush()
        assert not hazards.ledger_path(tmp_path).exists()

    def test_ledger_feeds_the_verdict(self, tmp_path) -> None:
        """End to end: what gatewayd observed withdraws the recommendation."""
        led = hazards.HazardLedger(hazards.ledger_path(tmp_path))
        led.record("srv", hazards.HAZARD_UNATTRIBUTABLE_NOTIFICATION)
        led.flush()

        observed = hazards.load_ledger(tmp_path).codes_for("srv")
        verdict = assess(
            ShareEvidence(
                name="srv", probe_ok=True, capabilities={}, observed_hazards=observed
            )
        )
        assert verdict.strength is Strength.REFUTED


@pytest.mark.parametrize(
    "evidence",
    [
        ShareEvidence(name="a", probe_ok=False),
        ShareEvidence(name="b", probe_ok=True, capabilities={}),
        ShareEvidence(name="c", is_stdio=False),
    ],
)
def test_to_dict_is_json_serialisable(evidence: ShareEvidence) -> None:
    """The verdict crosses an HTTP boundary; it must survive json.dumps."""
    json.dumps(assess(evidence).to_dict())


class TestBackendRecordsHazards:
    """The writer side. Without these the ledger is a declaration, not a signal."""

    @staticmethod
    def _backend(server_name: str, *, exclusive_token: str = "") -> object:
        """A Backend-shaped stand-in for the two fields ``_record_hazard`` reads.

        Deliberately not a MagicMock: the point is to pin that the method reads
        ``pool_key.server_name`` and ``exclusive_token`` — the REAL field names
        on ``Backend`` — so a rename cannot leave this passing against a mock
        that would answer to anything.
        """
        from kiro_crew.mcp_gateway.backend import Backend

        obj = object.__new__(Backend)
        obj.pool_key = SimpleNamespace(server_name=server_name)  # type: ignore[attr-defined]
        obj.exclusive_token = exclusive_token  # type: ignore[attr-defined]
        return obj

    def test_shared_backend_records(self, tmp_path, monkeypatch) -> None:
        monkeypatch.setattr(hazards, "_sink", hazards.HazardLedger(hazards.ledger_path(tmp_path)))
        backend = self._backend("srv")
        backend._record_hazard(hazards.HAZARD_UNROUTABLE_SERVER_REQUEST)  # type: ignore[attr-defined]
        hazards.flush_sink()
        assert hazards.load_ledger(tmp_path).codes_for("srv") == (
            hazards.HAZARD_UNROUTABLE_SERVER_REQUEST,
        )

    def test_exclusive_backend_does_not_record(self, tmp_path, monkeypatch) -> None:
        """A 1:1 backend legitimately owns its single client.

        The same frame there proves nothing about shareability, so recording it
        would disqualify servers for behaviour that is correct when unshared.
        """
        monkeypatch.setattr(hazards, "_sink", hazards.HazardLedger(hazards.ledger_path(tmp_path)))
        backend = self._backend("srv", exclusive_token="stub-uuid")
        backend._record_hazard(hazards.HAZARD_UNROUTABLE_SERVER_REQUEST)  # type: ignore[attr-defined]
        hazards.flush_sink()
        assert hazards.load_ledger(tmp_path).as_dict() == {}

    def test_no_sink_installed_is_a_silent_no_op(self, monkeypatch) -> None:
        """The stub process and unit tests never install a sink."""
        monkeypatch.setattr(hazards, "_sink", None)
        assert hazards.record_observed("srv", hazards.HAZARD_UNROUTABLE_SERVER_REQUEST) is False
        hazards.flush_sink()  # must not raise

    def test_both_observation_sites_call_the_recorder(self) -> None:
        """Ratchet: the two hazard sites must stay wired to the ledger.

        Asserted on the source because reproducing either frame end to end
        needs a live shared backend and a misbehaving server; the value here is
        catching a future edit that deletes the call while keeping the log line.
        """
        from pathlib import Path as _Path

        import kiro_crew.mcp_gateway.backend as backend_mod

        src = _Path(backend_mod.__file__).read_text(encoding="utf-8")
        assert src.count("self._record_hazard(") == 2, "expected exactly two hazard sites"
        assert "hazards.HAZARD_UNATTRIBUTABLE_NOTIFICATION" in src
        assert "hazards.HAZARD_UNROUTABLE_SERVER_REQUEST" in src
