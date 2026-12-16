"""Paired local Ollama benchmark. Does not pull weights or change server configuration."""
import argparse
import http.client
import json
import random
import re
import statistics
import time
from pathlib import Path


def api(path, payload=None):
    con=http.client.HTTPConnection('127.0.0.1',11434,timeout=300)
    try:
        start=time.perf_counter()
        con.request('GET' if payload is None else 'POST','/api/'+path,
                    None if payload is None else json.dumps(payload),{'Content-Type':'application/json'})
        r=con.getresponse()
        if r.status != 200:
            raise ValueError(f'HTTP {r.status}')
        if payload is None:
            return json.load(r)
        return parse_stream(r,start)
    finally:
        con.close()


def parse_stream(response, started, clock=time.perf_counter):
    first=None
    output=[]
    for line in response:
        chunk=json.loads(line)
        if 'error' in chunk:
            raise ValueError('server error')
        if chunk.get('response'):
            if first is None:
                first=clock()-started
            output.append(chunk['response'])
        if chunk.get('done'):
            if first is None:
                raise ValueError('no visible output')
            metrics=dict(ttft_ms=first*1000,load_ms=chunk['load_duration']/1e6,
                         wall_ms=(clock()-started)*1000)
            for k,field in [('eval','decode'),('prompt_eval','prefill')]:
                n=chunk[k+'_count']
                ns=chunk[k+'_duration']
                if n<=0 or ns<=0:
                    raise ValueError('empty sample')
                metrics[field+'_tps']=n*1e9/ns
                metrics[field+'_tokens']=n
            return metrics,''.join(output)
    raise ValueError('incomplete stream')


def summary(rows):
    if any('error' in r or not r.get('retrieval') for r in rows):
        return {'status':'reject','reason':'error or retrieval failure'}
    groups={k:[r for r in rows if r['arm']==k and not r['warmup']] for k in 'AB'}
    if not groups['A'] or len(groups['A'])!=len(groups['B']):
        return {'status':'reject','reason':'unbalanced experiment'}
    fields=['prefill_tps','decode_tps','ttft_ms','wall_ms','load_ms','prefill_tokens','decode_tokens']
    med={k:{m:statistics.median(r[m] for r in group) for m in fields} for k,group in groups.items()}
    return dict(status='measurements only',medians=med,
                decode_ratio=med['B']['decode_tps']/med['A']['decode_tps'],
                ttft_ratio=med['B']['ttft_ms']/med['A']['ttft_ms'])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',help='exact local tag')
    p.add_argument('--option',choices=['num_batch','num_thread','num_ctx'],default='num_batch')
    p.add_argument('--a',type=int,default=128)
    p.add_argument('--b',type=int,default=256)
    p.add_argument('--blocks',type=int,choices=range(1,11),default=2)
    p.add_argument('--lines',type=int,default=120)
    p.add_argument('--out',type=Path,default=Path('bench.json'))
    args=p.parse_args()
    bounds={'num_ctx':(1024,32768),'num_batch':(1,2048),'num_thread':(1,64)}
    low,high=bounds[args.option]
    if args.a==args.b or not all(low<=v<=high for v in (args.a,args.b)) or not 1<=args.lines<=3000:
        p.error('Check A/B bounds, lines and distinct values.')
    if args.out.exists():
        p.error('Choose a new report file.')
    tag=next((x for x in api('tags')['models'] if x['name']==args.model),None)
    if not tag or 'cloud' in args.model.lower() or tag.get('remote_model') or tag.get('remote_host'):
        p.error('Use a locally installed, non-cloud model with explicit tag.')
    rows=[]
    report=dict(model=tag['name'],digest=tag['digest'],server=api('version')['version'],
                option=args.option,a=args.a,b=args.b,lines=args.lines,rows=rows)
    for i,arm in enumerate('AB'+'ABBA'*args.blocks):
        rng=random.Random(i)
        needle=str(rng.randrange(10000000,99999999))
        prompt=f'Batch {i}. Reference number {needle}.\n'+''.join(
            f'Item {j} amount {rng.randrange(100,999)}\n' for j in range(args.lines))
        prompt+='Repeat the reference number first, then describe the table in two sentences.'
        opts=dict(temperature=0,seed=17,num_predict=96,num_ctx=4096)
        opts[args.option]=args.a if arm=='A' else args.b
        row=dict(arm=arm,warmup=i<2)
        try:
            metrics,text=api('generate',dict(model=args.model,prompt=prompt,options=opts,stream=True))
            row.update(metrics,retrieval=bool(re.search(r'(?<!\d)'+needle+r'(?!\d)',text)))
        except (ValueError,TypeError,KeyError,OSError,http.client.HTTPException) as e:
            row['error']=type(e).__name__
        rows.append(row)
        print(i,arm,row.get('error',row.get('retrieval')),flush=True)
        if 'error' in row:
            break
    report['summary']=summary(rows)
    with args.out.open('x') as out:
        json.dump(report,out,indent=2)
    print(report['summary'])
    return int(report['summary']['status']=='reject')


if __name__=='__main__':
    try:
        raise SystemExit(main())
    except (OSError,ValueError,KeyError) as e:
        raise SystemExit('Check localhost Ollama, model tag and output directory: '+type(e).__name__)

