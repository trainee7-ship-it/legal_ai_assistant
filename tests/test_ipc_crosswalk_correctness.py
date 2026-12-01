"""AUD-006: IPC 302 was crosswalked to BNS 101 (the definition of murder).

IPC s.302 is "Punishment for murder"; its BNS counterpart is s.103 ("Whoever
commits murder shall be punished with death or imprisonment for life ...").
BNS s.101 corresponds to IPC s.300 (the definition of murder). Both texts were
confirmed in the indexed BNS PDF. Before the fix, "Section 302 IPC equivalent
in BNS" answered "Section 101", quoting the definition instead of the
punishment.
"""

import pytest

from app.intent.detector import parse_section_lookup, parse_section_lookup_act
from app.rag.query_rewriter import IPC_TO_BNS_CROSSWALK

# IPC section -> BNS section, from the official IPC-to-BNS concordance, for the
# provisions this table covers. Every value here was also cross-checked against
# the section text in the indexed Bharatiya Nyaya Sanhita.
OFFICIAL = {
    "420": "318",  # cheating
    "302": "103",  # punishment for murder
    "300": "101",  # murder (definition)
    "299": "100",  # culpable homicide
    "304b": "80",  # dowry death
    "375": "63",  # rape (definition)
    "376": "64",  # punishment for rape
    "379": "303",  # theft
}


@pytest.mark.parametrize(("ipc", "bns"), sorted(OFFICIAL.items()))
def test_crosswalk_matches_the_official_concordance(ipc: str, bns: str) -> None:
    assert IPC_TO_BNS_CROSSWALK[ipc][0] == bns


def test_no_unreviewed_entries_slip_into_the_table() -> None:
    assert set(IPC_TO_BNS_CROSSWALK) == set(OFFICIAL), (
        "a new crosswalk entry needs an entry in OFFICIAL, verified against the BNS text"
    )


@pytest.mark.parametrize(
    ("query", "section"),
    [("IPC 302", "103"), ("Section 302 IPC", "103"), ("IPC 300", "101"), ("IPC 420", "318")],
)
def test_ipc_lookup_resolves_to_the_correct_bns_section(query: str, section: str) -> None:
    assert parse_section_lookup(query) == section
    assert parse_section_lookup_act(query) == "BNS"
