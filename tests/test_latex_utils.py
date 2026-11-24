import os
from robotdataprocess.utils import latex_utils
import unittest

@unittest.skipIf(os.getenv("SKIP_PURE_PYTHON_TESTS") == "True", "Skipping pure python tests")
class TestEscapeLatex(unittest.TestCase):

    def test_escape_latex(self):
        """ Test that every LaTeX special character is escaped exactly once and other text is unchanged. """
        cases = [("", ""), ("plain text 123", "plain text 123"),
                 ("_%&#$", r"\_\%\&\#\$"), ("{}", r"\{\}"),
                 ("~^", r"\textasciitilde{}\textasciicircum{}"),
                 # The braces in a backslash's replacement must not be escaped again
                 ("a\\b{c}", r"a\textbackslash{}b\{c\}"),
                 ("MeronomyMatcher (ours)", "MeronomyMatcher (ours)")]
        for raw, escaped in cases:
            with self.subTest(raw=raw):
                self.assertEqual(latex_utils.escape_latex(raw), escaped)


if __name__ == "__main__":
    unittest.main()
