"""Compare reversed A/B experiments, keeping both ratios in the original B/A direction."""
import argparse
import json
import math
from pathlib import Path
from bench import summary


def compare(first, reverse):
    for key in ('model', 'digest', 'server', 'option', 'lines'):
        if not first[key] or first[key] != reverse[key]:
            raise ValueError(f'Incompatible {key}')
    if (first['a'] == first['b'] or first['a'] != reverse['b'] or first['b'] != reverse['a']):
        raise ValueError('Expected opposite A/B order')
    count = len(first['rows'])
    if len(reverse['rows']) != count or count < 6 or (count-2) % 4:
        raise ValueError('Expected equal numbers of complete blocks')
    for run in (first,reverse):
        pattern = 'AB' + 'ABBA' * ((count-2)//4)
        for i,row in enumerate(run['rows']):
            if row['arm'] != pattern[i] or row['warmup'] is not (i < 2):
                raise ValueError('Unexpected trial order')
            if 'error' in row or row.get('retrieval') is not True:
                raise ValueError('Failed quality check')
            for metric in ('ttft_ms','decode_tps','prefill_tps','prefill_tokens','decode_tokens','load_ms','wall_ms'):
                v = row[metric]
                if type(v) not in (int,float) or not math.isfinite(v) or v < 0 or (v == 0 and metric != 'load_ms'):
                    raise ValueError('Invalid measurement')
    forward, backward = (summary(r['rows'])['medians'] for r in (first, reverse))
    result = dict(option=first['option'], baseline=first['a'], candidate=first['b'])
    for k in ('decode_tps','prefill_tps','ttft_ms','wall_ms'):
        ratios = [forward['B'][k]/forward['A'][k],backward['A'][k]/backward['B'][k]]
        result[k] = {'ratios': ratios, 'same_direction': (ratios[0]-1)*(ratios[1]-1)>0}
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('first',type=Path)
    p.add_argument('reverse',type=Path)
    args = p.parse_args()
    try:
        print(json.dumps(compare(json.loads(args.first.read_text()),json.loads(args.reverse.read_text())),indent=2))
    except (OSError,ValueError,TypeError,KeyError,ArithmeticError) as err:
        p.error(str(err))
