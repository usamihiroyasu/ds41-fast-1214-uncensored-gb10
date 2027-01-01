import unittest
from importlib.util import find_spec


@unittest.skipUnless(find_spec('numpy'), 'optional NumPy reference')
class Controls(unittest.TestCase):
    def test_sensitivity(self):
        import controls as c
        x=bytearray(5120*8192)
        x[:8192]=bytes([56])*8192
        x[:2048]=bytes([64])*2048  # avoid cancellation across quarters
        s=bytes([127])*(160*256)
        for rows,want in [(c.p.ROWS,False),(c.pairs,True),(c.dense,True)]:
            ref=c.run(x,s,rows,[0])
            self.assertEqual(bool(c.dif(ref['normal'],ref['first_only'])['words']),want)
            self.assertEqual(bool(c.dif(ref['normal'],ref['drop_lane_1'])['words']),rows is not c.pairs)
