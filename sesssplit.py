import json
n=0
out=open('C:/Users/grego/sesssplit_out.txt','w',encoding='utf-8')
for i,line in enumerate(open('C:/Users/grego/.local/share/muse/sessions/2026/11/04/01a1a812-e2e9-7413-b403-a1b428f58e4d/session.jsonl',encoding='utf-8')):
    try: r=json.loads(line)
    except: continue
    m=json.dumps(r.get('message',{}))
    if 'symbol-detect' in m and 'split_one' in m:
        out.write('=== line %d seq %s type %s ===\n' % (i, r.get('seq'), r.get('type')))
        out.write(m[:6000]+'\n\n'); n+=1
out.close(); print('records:',n)
