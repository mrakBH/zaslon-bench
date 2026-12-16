import unittest
from compare import compare


def fixture(reverse):
    rows = []
    for i,arm in enumerate('ABABBA'):
        fast = (arm == 'B') != reverse
        rows.append(dict(arm=arm,warmup=i<2,retrieval=True,ttft_ms=20 if fast else 40,
                         decode_tps=8 if fast else 4,prefill_tps=20,prefill_tokens=40,
                         decode_tokens=20,load_ms=0,wall_ms=100))
    a,b = (256,128) if reverse else (128,256)
    return dict(model='demo',digest='test',server='x',option='num_batch',lines=20,a=a,b=b,rows=rows)


class Report(unittest.TestCase):
    def test_alignment(self):
        r = compare(fixture(False),fixture(True))
        self.assertEqual(r['decode_tps']['ratios'],[2,2])
        self.assertEqual(r['ttft_ms']['ratios'],[0.5,0.5])

    def test_reject(self):
        for k,v in [('digest','other'),('lines',3),('a',1),('rows',[])]:
            with self.assertRaises(ValueError):
                compare(fixture(False),dict(fixture(True),**{k:v}))
        for k,v in [('retrieval',False),('arm','B'),('ttft_ms',float('nan'))]:
            r = fixture(True)
            r['rows'][2][k] = v
            with self.assertRaises(ValueError):
                compare(fixture(False),r)
