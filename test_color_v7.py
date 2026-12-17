import copy
import unittest
from color_v7 import apply_pants_correction, candidate_pants
from export_multicolor_v5 import FEATURES, multicolor_record

def fixture(black_share=65.43, gray_share=33.72, black_rgb=(35,35,35), gray_rgb=(66,65,68), neutral=99.57):
    groups = [dict(name='black',rgb=list(black_rgb),share_percent=black_share),
              dict(name='gray',rgb=list(gray_rgb),share_percent=gray_share)]
    return {'region_score': .98, 'color_candidates':copy.deepcopy(groups), 'color_diagnostics':{
        'neutral_percent':neutral,'all_color_groups':copy.deepcopy(groups),
        'clusters_before_merging':copy.deepcopy(groups)}}

class Tests(unittest.TestCase):
    def test_two_charcoal_patterns(self):
        for detail in [fixture(),fixture(66.89,32.32,gray_rgb=(66,66,69))]:
            g={'pants':'black','upper_clothes':'red'}
            raw=copy.deepcopy(detail['color_candidates'])
            self.assertTrue(apply_pants_correction(g,{'pants':detail}))
            self.assertEqual(g,{'pants':'gray','upper_clothes':'red'})
            self.assertEqual(detail['color_candidates'],raw)
    def test_black_majority(self):
        self.assertFalse(candidate_pants(fixture(88,11)))
    def test_very_dark_black(self):
        self.assertFalse(candidate_pants(fixture(65,34,(10,10,10))))
    def test_chromatic_black(self):
        self.assertFalse(candidate_pants(fixture(65,34,(6,16,26))))
    def test_blue_and_missing_unchanged(self):
        for g in [{'pants':'blue'}, {'pants':None},{}]:
            before=copy.deepcopy(g)
            self.assertFalse(apply_pants_correction(g,{'pants':fixture()}))
            self.assertEqual(g,before)
    def test_multicolor_override(self):
        d=fixture(); g={'pants':'black'}; apply_pants_correction(g,{'pants':d})
        row={k:'None' for k in FEATURES}; row['pants']='Gray'
        result=multicolor_record(row,{'image':'test','csv_row':1,'garments':{'pants':d}})
        self.assertEqual(result['features']['pants'],['Black','Gray'])
        self.assertEqual(result['garment_details']['pants']['classifier_color'],'Gray')
        del d['classifier_color_decision']
        with self.assertRaises(ValueError):
            multicolor_record(row,{'image':'test','csv_row':1,'garments':{'pants':d}})
if __name__=='__main__': unittest.main()
