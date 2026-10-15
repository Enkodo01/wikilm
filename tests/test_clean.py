from collections import Counter

from wikilm.data.clean import assign_bucket, assign_split, clean_text, is_disambiguation


def test_tail_sections_and_categories_removed():
    text = (
        "Body text.\n\nHistory\n\nMore text.\n\n"
        "See also\n Other page\n\nReferences\n\nCities in X\n"
    )
    assert clean_text(text) == "Body text.\n\nHistory\n\nMore text."


def test_heading_with_trailing_space_is_matched():
    assert clean_text("Body.\n\nExternal links \n\nSite") == "Body."


def test_empty_parens_and_spacing():
    raw = "Aargau ( , ), more formally the Canton of Aargau (; ; ; ), is west of Zürich,  south."
    assert (
        clean_text(raw) == "Aargau, more formally the Canton of Aargau, is west of Zürich, south."
    )


def test_leading_punct_in_parens():
    raw = "Vadim Abdrashitov (,; 19 January 1945 – 12 February 2023) was"
    assert clean_text(raw) == "Vadim Abdrashitov (19 January 1945 – 12 February 2023) was"


def test_list_indent_and_blank_lines():
    assert clean_text(" a\n\n\n\n b ") == "a\n\nb"


def test_disambiguation():
    assert is_disambiguation("Aba", "Aba may refer to:\n\nAnimals")
    assert is_disambiguation("Mercury (disambiguation)", "Mercury is")
    assert not is_disambiguation("Aarau", "Aarau is a town.")


def test_split_is_deterministic_and_proportional():
    ids = [str(i) for i in range(200_000)]
    assert [assign_split(i) for i in ids[:100]] == [assign_split(i) for i in ids[:100]]
    counts = Counter(assign_split(i) for i in ids)
    assert 0.002 < counts["val"] / len(ids) < 0.004
    assert 0.002 < counts["test"] / len(ids) < 0.004


def test_buckets_are_balanced():
    counts = Counter(assign_bucket(str(i), 8) for i in range(80_000))
    assert len(counts) == 8
    assert min(counts.values()) > 9_000
