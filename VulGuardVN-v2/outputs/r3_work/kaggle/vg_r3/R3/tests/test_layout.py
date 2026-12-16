"""Run from R3 with python -m unittest discover -s tests -p test_layout.py."""
import random
import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from layout import VARIANTS, audit, transform, variants


class LayoutTest(unittest.TestCase):
    def test_two_disjoint_interventions(self):
        s = " \t int f() { \t\n    int x = 1; \r\n  \t\n\treturn x;\t  \n}  "
        trail = " \t int f() {\n    int x = 1;\r\n  \t\n\treturn x;\n}"
        self.assertEqual(variants(s), {"trail": trail, "lead": s[3:], "both": trail[3:]})
        self.assertEqual(audit(s)["lead_removed_chars"], 3)
        self.assertEqual(audit(s)["trail_removed_chars"], 8)

    def test_first_physical_line_only(self):
        for s in ("", "\n", "\t", "  \t \n   int f();\n", "\r\n   int f();", " \t// x\n   z"):
            self.assertEqual(transform(s, "lead"), s)
        self.assertEqual(transform("  a\n    b", "lead"), "a\n    b")

    def test_comment_and_directive_lines_fully_preserved(self):
        p = ("  /* a  \n  \"strange\" // text  \r\n   */  int x;  \n"
             "int b; // c \"   \n #define A 1  \n%:define B 2\t \n??=pragma once   \n")
        self.assertEqual(transform(p + " int y;  \n", "both"), p + " int y;\n")
        self.assertEqual(audit(p)["protected_lines"], 7)

    def test_quotes_and_escapes(self):
        s = "  " + r"""char q = '\''; auto p = "  a\"   /* // # %: */\t  ";""" + "\t\n"
        self.assertEqual(transform(s, "both"), s[2:-2] + "\n")
        self.assertEqual(transform('  foo("ERROR");   ', "both"), 'foo("ERROR");')
        self.assertEqual(transform('  foo("x"); // s \t', "both"), '  foo("x"); // s \t')

    def test_ambiguous_snippets_remain_intact(self):
        for frag in ("x\\\ny", "x\\  \r\ny", "x??/  \ny", "x\\  ", "x /* y", 'x = "a  ',
                     "char y = 'x", "x */  ", "a\rb", "a\x00b", "\ufeffx", "x\u2028y", "x\f"):
            s = "   a  \n" + frag
            self.assertIsNotNone(audit(s)["skip_reason"])
            self.assertEqual(variants(s), {k: s for k in VARIANTS})
        for prefix in ("R", "u8R", "uR", "UR", "LR"):
            s = '  auto s = ' + prefix + '"abc(line   \n  x   \n)abc";   \n'
            self.assertEqual(audit(s)["skip_reason"], "possible_raw_literal")
            self.assertEqual(transform(s, "both"), s)

    def test_synthetic_newlines_and_order(self):
        rng = random.Random(20261213)
        choices = ["   int f(){ ", "   return 1; \t", "  }  ", "\t ", " // abc  ", " /*x*/   ",
                   "#pragma once  ", "\tcall(\"  // \");   ", "  ", "  flag();", "\tchar c = ' ';  "]
        for _ in range(300):
            s = "".join(rng.choice(choices) + rng.choice(["\r\n", "\n"])
                        for _ in range(rng.randint(1, 12))) + rng.choice(["", "} \t"])
            v = variants(s)
            self.assertEqual(v["both"], transform(v["lead"], "trail"))
            self.assertEqual(v["both"], transform(v["trail"], "lead"))
            self.assertEqual(len(s) - len(v["both"]),
                             audit(s)["lead_removed_chars"] + audit(s)["trail_removed_chars"])
            for k, text in v.items():
                self.assertEqual(text, transform(text, k))
                self.assertEqual(re.findall(r"\r\n|\n", s), re.findall(r"\r\n|\n", text))
                self.assertEqual(re.sub(r"[ \t]", "", s), re.sub(r"[ \t]", "", text))

    def test_invalid_arguments(self):
        with self.assertRaises(ValueError):
            transform("abc", "cx")
        with self.assertRaises(TypeError):
            transform(None, "trail")


if __name__ == "__main__":
    unittest.main()
