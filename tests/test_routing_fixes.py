"""Lock in the routing fixes (named-section guard, tightened proc/rate hints)."""
from gst_rag.query import understand, route
from gst_rag.query.router import Route


def _r(q):
    return route(understand(q)).value


# FIX A — named section → interpret the provision, not rate/procedural
def test_named_section_not_procedural():
    assert _r("Who must compulsorily obtain GST registration under section 24?") == "provision"
    assert _r("What is the late fee for not filing GST return under section 47?") == "provision"
    assert _r("What is the procedure for a GST audit under section 65?") == "provision"


def test_named_section_not_rate():
    assert _r("What was the interest rate on delayed tax under section 50?") == "provision"


# FIX B — bare nouns no longer force procedural
def test_bare_registration_not_procedural():
    assert _r("What are the GST registration requirements for a non-resident?") == "provision"
    assert _r("Can a person below the threshold voluntarily obtain registration?") == "provision"


# FIX C — bare "percentage" / "interest rate" no longer force rate
def test_percentage_and_interest_rate_not_rate():
    assert _r("What is the mandatory pre-deposit percentage for filing an appeal?") != "rate"
    assert _r("Is there a reduced interest rate on tax paid voluntarily?") != "rate"


# Preserved: genuine procedural + rate still route correctly
def test_genuine_procedural_preserved():
    assert _r("How to generate an e-way bill before movement of goods?") == "procedural"
    assert _r("How to make a payment through Form GST DRC-03?") == "procedural"


def test_genuine_rate_preserved():
    assert _r("What is the GST rate on restaurant food services?") == "rate"
    assert _r("What is the GST rate on HSN 9403?") == "rate"


# Preserved: genuine multi_hop still routes multi_hop
def test_genuine_multihop_preserved():
    assert _r("How does section 16 interact with Rule 42 for input tax credit?") == "multi_hop"


# --- broad conceptual gate ("what is GST?" -> general tier, not §9 trivia) ---

def test_broad_conceptual_matches_umbrella_questions():
    from gst_rag.query.router import is_broad_conceptual
    from gst_rag.query.understanding import understand
    for q in ("What is GST?", "what is gst", "Explain GST", "How does GST work?",
              "What is the Goods and Services Tax?", "explain gst in simple terms",
              "What is IGST?"):
        assert is_broad_conceptual(understand(q)), q


def test_broad_conceptual_leaves_real_questions_alone():
    from gst_rag.query.router import is_broad_conceptual
    from gst_rag.query.understanding import understand
    for q in ("What is input tax credit under Section 16?",
              "What is the GST rate on cement?",
              "What is GST liability for e-commerce operators?",
              "what is reverse charge",
              "How does GST apply to free samples?"):
        assert not is_broad_conceptual(understand(q)), q


# --- Q11 regression (2026-07-06): "late fee for delay in filing GSTR-1" fell to the
# general tier (0.268) and answered from model memory. §47 (levy of late fee) and §37
# (GSTR-1 = details of outward supplies) are now concept-anchored so the named-provision
# machinery grounds the answer in the statute. ---

def test_gstr1_late_fee_anchors_sections_47_and_37():
    qa = understand("How is the late fee calculated for delay in filing GSTR-1?")
    assert "47" in qa.sections, qa.sections
    assert "37" in qa.sections, qa.sections


def test_late_fee_anchor_covers_generic_return_phrasing():
    qa = understand("What is the late fee for delayed filing of returns?")
    assert "47" in qa.sections, qa.sections


def test_gstr1_anchor_does_not_match_gstr10_or_11():
    qa = understand("What is the late fee for GSTR-10 final return?")
    assert "37" not in qa.sections, qa.sections
    qa2 = understand("Who files GSTR-11?")
    assert "37" not in qa2.sections, qa2.sections


def test_interest_query_not_hijacked_by_late_fee_anchor():
    qa = understand("What is the rate of interest for late payment of GST under Section 50?")
    assert "47" not in qa.sections, qa.sections
