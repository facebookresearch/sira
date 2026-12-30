# Copyright (c) Meta Platforms, Inc. and affiliates.
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for GrepIndex.search_or match positions."""

from sira.grep import GrepIndex

# "İ" (U+0130) lowercases to two code points, "i" + U+0307, so every one of
# them before a match shifts its position in the lowercased text by one.
DOTTED_I = "\u0130"


def _search_or(texts, pattern, max_matches=1000):
    return GrepIndex(texts).search_or(pattern, max_matches)


class TestSearchOrPositions:
    """Positions returned by search_or index the original text."""

    def test_ascii(self):
        text = "hello brave new world"
        assert _search_or([text], "new") == [(0, 12)]
        assert text[12:15] == "new"

    def test_match_at_zero(self):
        assert _search_or(["abc def"], "abc") == [(0, 0)]
        assert _search_or([f"abc {DOTTED_I}"], "abc") == [(0, 0)]

    def test_expansion_before_match(self):
        text = f"{DOTTED_I} abc"
        assert text.lower().find("abc") == 3
        assert _search_or([text], "abc") == [(0, 2)]

    def test_several_expansions_before_match(self):
        text = f"{DOTTED_I * 3} x {DOTTED_I}stanbul abc"
        pos = text.find("abc")
        assert _search_or([text], "ABC") == [(0, pos)]
        assert text[pos:pos + 3] == "abc"

    def test_expansion_only_after_match(self):
        assert _search_or([f"x abc {DOTTED_I * 2}"], "abc") == [(0, 2)]

    def test_match_starting_with_expanding_char(self):
        text = f"{DOTTED_I}{DOTTED_I} {DOTTED_I}stanbul"
        assert _search_or([text], f"{DOTTED_I}stanbul") == [(0, 3)]

    def test_length_preserving_context_casing(self):
        # Final sigma lowercases by context but keeps the length.
        assert _search_or(["ΟΔΟΣ abc"], "abc") == [(0, 5)]

    def test_or_uses_first_matching_part(self):
        text = f"beta {DOTTED_I} alpha"
        assert _search_or([text], "alpha | beta") == [(0, 7)]
        assert _search_or([text], "beta | alpha") == [(0, 0)]

    def test_or_order_and_dedup_unchanged(self):
        texts = ["only beta here", f"{DOTTED_I} alpha and beta"]
        assert _search_or(texts, "alpha|beta") == [(1, 2), (0, 5)]

    def test_max_matches_unchanged(self):
        texts = [f"{DOTTED_I} abc", "abc", f"x {DOTTED_I} abc"]
        assert len(_search_or(texts, "abc", max_matches=2)) == 2
        assert sorted(_search_or(texts, "abc")) == [(0, 2), (1, 0), (2, 4)]
