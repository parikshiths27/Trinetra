"""Unit tests for ANPR plate text normalization."""

import pytest

from trinetra.anpr.normalizer import PlateTextNormalizer


class TestPlateTextNormalizer:
    """Verify conservative normalization rules."""

    def setup_method(self):
        self.normalizer = PlateTextNormalizer()

    def test_basic_indian_plate(self):
        assert self.normalizer.normalize("KA 01 AB 1234") == "KA01AB1234"

    def test_lowercase_conversion(self):
        assert self.normalizer.normalize("ka 01 ab 1234") == "KA01AB1234"

    def test_mixed_case(self):
        assert self.normalizer.normalize("Ka 01 aB 1234") == "KA01AB1234"

    def test_special_characters_removed(self):
        assert self.normalizer.normalize("KA-01-AB-1234") == "KA01AB1234"

    def test_dots_and_slashes_removed(self):
        assert self.normalizer.normalize("KA.01/AB.1234") == "KA01AB1234"

    def test_empty_string(self):
        assert self.normalizer.normalize("") == ""

    def test_whitespace_only(self):
        assert self.normalizer.normalize("   ") == ""

    def test_already_normalized(self):
        assert self.normalizer.normalize("KA01AB1234") == "KA01AB1234"

    def test_unicode_noise_removed(self):
        assert self.normalizer.normalize("KA©01«AB»1234") == "KA01AB1234"

    def test_preserves_all_alphanumerics(self):
        """Should NOT drop valid characters or invent new ones."""
        assert self.normalizer.normalize("MH 12 DE 1433") == "MH12DE1433"

    def test_no_aggressive_o_to_zero(self):
        """O should remain O — no aggressive substitution without context."""
        result = self.normalizer.normalize("KA O1 AB 1234")
        assert "O" in result  # O is preserved, not silently changed to 0

    def test_no_aggressive_i_to_one(self):
        """I should remain I — no aggressive substitution without context."""
        result = self.normalizer.normalize("KA 0I AB 1234")
        assert "I" in result  # I is preserved

    def test_tabs_and_newlines_removed(self):
        assert self.normalizer.normalize("KA\t01\nAB 1234") == "KA01AB1234"
