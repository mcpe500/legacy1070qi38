import sqlite3,sys,os
# usage: kernel_table.py sqlite NLAUNCH_SKIP   -> per-token kernel table (decode graph launches after SKIP)
db=sys.argv[1]; skip=int(sys.argv[2]) if len(sys.argv)>2 else 1
c=sqlite3.connect(db); q=lambda s:c.execute(s).fetchall()
gl=sorted(q("select start from CUPTI_ACTIVITY_KIND_RUNTIME r join StringIds s on s.id=r.nameId where s.value like 'cudaGraphLaunch%'"))[skip:]
t0=gl[0][0]; n=len(gl)
rows=q(f"select s.value,count(*),sum(k.end-k.start),avg(k.end-k.start) from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.demangledName where k.start>={t0} group by s.value order by 3 desc")
tot=sum(r[2] for r in rows)
print(f"tokens={n} kernel_ms/token={tot/n/1e6:.3f}")
for v,cnt,sm,av in rows[:14]:
    print(f"{sm/n/1e6:8.3f} ms/tok {sm/tot*100:5.1f}% {cnt/n:7.1f} launches/tok avg {av/1e3:8.1f} us  {v[:90]}")
