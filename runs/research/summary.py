import json,sys,collections,statistics as st
g=collections.defaultdict(list)
for l in open(sys.argv[1]): r=json.loads(l); g[r["data"],r["variant"]].append(r)
for (d,v),rs in sorted(g.items()):
    rs.sort(key=lambda r:r["seed"]); m=[round(r["main"],4) for r in rs]
    print(f"{d:10}{v:5} seeds {[r['seed'] for r in rs]} test loss {st.mean(r['test'] for r in rs):.4f} rmse/accuracy {st.mean(m):.4f} {m} {st.mean(r['secs'] for r in rs):.0f}s")
