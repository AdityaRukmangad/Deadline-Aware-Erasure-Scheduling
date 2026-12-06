"""Phase-0 novelty audit: OpenAlex search sweep (2019+). Usage: python openalex_sweep.py out.json. Run 2026-12-06."""
import urllib.request,urllib.parse,json,sys,time
qs=['unlearning deadline','unlearning scheduling','unlearning batching requests','unlearning request arrival','unlearning retraining frequency','unlearning concept drift retraining','right to be forgotten retraining schedule','deletion requests model retraining cost','forget requests batch retrain','unlearning service latency requests','unlearning periodic retraining']
out={}
for q in qs:
    u="https://api.openalex.org/works?"+urllib.parse.urlencode({"search":q,"per-page":50,"filter":"from_publication_date:2019-01-01","select":"id,title,publication_year,primary_location,abstract_inverted_index,cited_by_count,doi"})
    try: r=json.load(urllib.request.urlopen(u,timeout=90))
    except Exception as e: print(q,e,file=sys.stderr); continue
    for w in r["results"]:
        inv=w.get("abstract_inverted_index") or {}
        pos=sorted((p,t) for t,ps in inv.items() for p in ps)
        ab=" ".join(t for _,t in pos)
        src=((w.get("primary_location") or {}).get("source") or {}).get("display_name")
        o=out.setdefault(w["id"],{"title":w["title"],"year":w["publication_year"],"venue":src,"cites":w["cited_by_count"],"doi":w["doi"],"abs":ab,"q":[]}); o["q"].append(q)
    print(q,len(r["results"]),file=sys.stderr); time.sleep(1)
json.dump(out,open(sys.argv[1],"w"))
