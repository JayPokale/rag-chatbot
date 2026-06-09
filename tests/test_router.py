from gst_rag.query import route, understand
from gst_rag.query.router import Route


def test_rate_route():
    qa = understand("What is the GST rate on cement HSN 2523?")
    assert route(qa) == Route.rate
    assert "2523" in qa.hsn_codes


def test_provision_route():
    qa = understand("What is the GST treatment of input tax credit for motor vehicles?")
    assert route(qa) in (Route.provision, Route.multi_hop)


def test_abbrev_expansion():
    qa = understand("ITC on RCM supplies")
    assert "input tax credit" in qa.normalized.lower()
    assert "reverse charge" in qa.normalized.lower()


def test_as_of_parsing():
    qa = understand("ITC rules for purchase made in March 2021")
    assert qa.as_of is not None and qa.as_of.year == 2021


def test_multi_hop_on_multiple_provisions():
    """>=2 distinct provisions named -> multi_hop (Gap 3: cross-provision queries must
    reach the graph). This is the live query that wrongly routed to provision."""
    qa = understand("How does section 16 relate to the apportionment of credit under "
                    "Rule 42 and the exclusions in section 17?")
    assert route(qa) == Route.multi_hop


def test_multi_hop_on_relational_cue_single_provision():
    qa = understand("How does section 16 relate to input tax credit eligibility?")
    assert route(qa) == Route.multi_hop          # 'relate' cue, even with one provision


def test_multi_hop_two_rules_difference():
    qa = understand("What is the difference between Rule 86A and Rule 86B restrictions?")
    assert route(qa) == Route.multi_hop


def test_single_provision_stays_provision():
    """No regression: a single-provision query must NOT escalate to multi_hop."""
    assert route(understand("What are the conditions under section 16?")) == Route.provision
    assert route(understand("What does Rule 86A say about blocking the ledger?")) == Route.provision


def test_subsections_of_same_section_not_multi_hop():
    """'16(2)' and '16(4)' are the same base section -> stays provision (not 2 provisions)."""
    assert route(understand("What is stated in section 16(2)?")) == Route.provision
