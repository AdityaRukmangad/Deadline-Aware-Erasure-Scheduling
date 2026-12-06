"""Phase-0 novelty audit: arXiv API keyword sweep ("machine unlearning" x spec section 10 terms). Run 2026-12-06. Writes arxiv_sweep.json to cwd."""
import urllib.request, urllib.parse, re, json, time, sys, html
terms=["scheduling","batching","batch","deadline","request arrival","retraining policy","concept drift","continual","streaming","SISA","online","queue","cost","delay","periodic retraining","compliance"]
seen={}
for t in terms:
    q=f'all:"machine unlearning" AND all:"{t}"' if ' ' in t else f'all:"machine unlearning" AND all:{t}'
    url="https://export.arxiv.org/api/query?"+urllib.parse.urlencode({"search_query":q,"max_results":200,"sortBy":"relevance"})
    for attempt in range(3):
        try: x=urllib.request.urlopen(url,timeout=90).read().decode(); break
        except Exception as e: time.sleep(5); x=""
    ents=re.findall(r'<entry>(.*?)</entry>',x,re.S)
    for e in ents:
        i=re.search(r'<id>http://arxiv.org/abs/(.*?)</id>',e).group(1)
        ti=" ".join(html.unescape(re.search(r'<title>(.*?)</title>',e,re.S).group(1)).split())
        ab=" ".join(html.unescape(re.search(r'<summary>(.*?)</summary>',e,re.S).group(1)).split())
        pub=re.search(r'<published>(.*?)</published>',e).group(1)[:10]
        seen.setdefault(i,{"id":i,"title":ti,"abs":ab,"date":pub,"hits":[]})["hits"].append(t)
    print(t,len(ents),file=sys.stderr); time.sleep(3)
json.dump(list(seen.values()),open("arxiv_sweep.json","w"))
print("unique",len(seen),file=sys.stderr)
