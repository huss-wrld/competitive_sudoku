import json,glob,re
for f in sorted(glob.glob('*.json')):
    rs=json.load(open(f)); mine=theirs=0; first=[r['score'] for r in rs if r['side']==0]; sec=[r['score'] for r in rs if r['side']==1]
    for r in rs:
        for e in r['err']:
            winner=int(re.search(r'Player (\d) wins',e)[1])-1
            if winner==r['side']: theirs+=1
            else: mine+=1
    print(f"{f[7:-5]:42} n={len(rs)} score {sum(r['score'] for r in rs)/len(rs):.3f} | starting {sum(first)/len(first):.2f}, second {sum(sec)/len(sec):.2f} | forfeits: Tempo {mine}, opponent {theirs}")
