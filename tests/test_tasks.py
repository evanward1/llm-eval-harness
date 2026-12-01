from evalharness.tasks import CONSTRAINTS, mc_prompt, build_ifeval_lite

def test_checkers():
    fns = {c[0]: c[2] for c in CONSTRAINTS}
    assert fns["lowercase"]("hello world") and not fns["lowercase"]("Hello")
    assert fns["three_bullets"]("* a\n* b\n* c") and not fns["three_bullets"]("* a\n* b")
    assert fns["end_phrase"]("x Is there anything else I can help with?")
    assert fns["two_paragraphs"]("a\n***\nb") and not fns["two_paragraphs"]("a ***b *** c")
    assert fns["no_commas"]("a b") and not fns["no_commas"]("a, b")

def test_prompt_and_items():
    assert mc_prompt("Q?", ["x", "y", "z", "w"]).endswith("D. w\nAnswer:")
    assert len(build_ifeval_lite()) == 100
