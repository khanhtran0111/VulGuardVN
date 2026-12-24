"""Unit tests with inert text, no actual cache needed."""
import unittest
from unique import unique_match, added_lines, evaluate, summarize
from text_rules import parse_patch

EXAMPLE='''diff --git a/example.c b/example.c
--- a/example.c
+++ b/example.c
@@ -1,4 +1,6 @@
+outside
 heading {
 A
+B
 B
 }
'''
LINES=['outside','heading {','A','B','B','}']
class Checks(unittest.TestCase):
    def sample(self):return parse_patch(EXAMPLE)
    def test_unique(self):
        status,counts,m=unique_match('heading {',self.sample(),lambda p:LINES)
        self.assertEqual(status,'unique')
        self.assertEqual(counts['pre_candidates'],1)
        self.assertEqual(evaluate(['heading {','A','}'],m)['within_span_exact'],1)
        self.assertEqual(evaluate(['heading {','A','B','}'],m)['observed'],'unchanged')
    def test_ambiguous(self):
        variants=self.sample()
        variants['two.c']=variants['example.c']
        self.assertEqual(unique_match('heading {',variants,lambda p:LINES)[0],'multiple_pre')
    def test_incomplete(self):
        self.assertEqual(unique_match('heading {',self.sample(),lambda p:None)[0],'incomplete_cache_or_patch')
        self.assertEqual(unique_match('heading {',self.sample(),lambda p:['bad'])[0],'incomplete_cache_or_patch')
    def test_scope(self):
        d=added_lines(self.sample()['example.c'],2,6)
        self.assertEqual(d['within_span'],{'B'})
        self.assertEqual(d['intersecting_hunks'],{'outside','B'})
    def test_count(self):
        h=self.sample()['example.c']
        rows=[dict(group='cue',pilot=0,pilot_commit=0,status='unique',**evaluate(stored,(['heading {','A','B','}'],h,2,6)))
              for stored in [['heading {','A','B','}'],['heading {','A','}'],['heading {','A','X','}']]]
        row=summarize(rows)[0]
        self.assertEqual((row['changed'],row['deletion_only'],row['fp'],row['tp']),(2,1,1,1))

if __name__=='__main__': unittest.main()
