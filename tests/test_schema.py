import unittest
from schema import FEATURE_COLUMNS,make_row
class SchemaTests(unittest.TestCase):
    def test_expected(self):
        row=make_row('Male','wheatish','black',{'upper_clothes':'green','pants':'blue','shoes':'white'})
        self.assertEqual(tuple(row),FEATURE_COLUMNS)
        self.assertEqual(list(row.values()),['Male','Wheatish','Black','Green','Blue','None','None','None','White'])
    def test_unknown(self):
        row=make_row('Unknown',None,None,{'hat':None})
        self.assertEqual(row['hat'],'Unknown')
        self.assertEqual(row['shoes'],'None')
        self.assertEqual(row['skin_color'],'Unknown')
    def test_invalid(self):
        with self.assertRaises(ValueError): make_row('Male','White','Black',{'bag':'blue'})
        with self.assertRaises(ValueError): make_row('Male','White','Black',{'pants':'invalid'})
if __name__=='__main__': unittest.main()
