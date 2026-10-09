"""License plate text normalization.

V0.4 implements conservative normalization:
- Uppercase conversion
- Whitespace / formatting noise removal
- Preservation of alphanumeric characters only

Aggressive locale-specific corrections (e.g. O→0, I→1 without context)
are intentionally deferred to a future version with contextual evidence.
"""

import re


class PlateTextNormalizer:
    """Normalize raw OCR text into a canonical plate string."""

    def normalize(self, raw_text: str) -> str:
        """Apply conservative normalization to raw OCR output.

        Steps:
            1. Convert to uppercase.
            2. Strip all characters that are not alphanumeric.
            3. Collapse any remaining whitespace.
            4. Strip leading/trailing whitespace.

        Args:
            raw_text: Raw string produced by OCR.

        Returns:
            Normalized plate text (uppercase, no spaces, alphanumeric only).
        """
        if not raw_text:
            return ""

        text = raw_text.upper()
        # Keep only A-Z and 0-9
        text = re.sub(r"[^A-Z0-9]", "", text)
        return text
