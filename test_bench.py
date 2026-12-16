import unittest, json, tempfile,sys
from unittest.mock import patch
from pathlib import Path
import bench

class Test(unittest.TestCase):
    def test_stream(self):
        chunks=[dict(thinking='first'),dict(response='word'),dict(done=True,load_duration=0,eval_count=4,eval_duration=500000000,prompt_eval_count=120,prompt_eval_duration=1000000000)]
        m,s=bench.parse_stream(map(json.dumps,chunks),0,iter([.4,.9]).__next__)
        self.assertEqual((s,m['decode_tps'],m['prefill_tps'],m['ttft_ms']),('word',8,120,400))
        with self.assertRaises(ValueError):
            bench.parse_stream([],0)
    def test_abba(self):
        def fake(path,data=None):
            if path=='tags':return {'models':[dict(name='demo:1',digest='test')]}
            if path=='version':return {'version':'fixture'}
            return {k:1 for k in ['ttft_ms','decode_tps','prefill_tps','prefill_tokens','decode_tokens','load_ms','wall_ms']},data['prompt'].split()[4].strip('.')
        with tempfile.TemporaryDirectory() as folder:
            out=Path(folder)/'r.json'
            with patch.object(bench,'api',fake),patch.object(sys,'argv',['bench.py','demo:1','--out',str(out)]):
                self.assertEqual(0,bench.main())
            data=json.loads(out.read_text())
            self.assertEqual(''.join(i['arm'] for i in data['rows']),'ABABBAABBA')
            self.assertEqual(1,data['summary']['decode_ratio'])
    def test_reject(self):
        self.assertEqual('reject',bench.summary([{'retrieval':False}])['status'])

