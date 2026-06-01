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
