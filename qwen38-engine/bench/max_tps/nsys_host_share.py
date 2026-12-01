import sqlite3,sys,statistics as S
db=sys.argv[1]; c=sqlite3.connect(db)
q=lambda s:c.execute(s).fetchall()
sid={i:v for i,v in q("select id,value from StringIds")}
gl=sorted(q("select start,end from CUPTI_ACTIVITY_KIND_RUNTIME r join StringIds s on s.id=r.nameId where s.value like 'cudaGraphLaunch%'"))
# decode window: first graph launch (T=1) ..  end of last GPU activity after last launch(+memcpy of x)
import os
gl=gl[int(os.environ.get("SKIP","0")):]
t0=gl[0][0]
act=q(f"select start,end from CUPTI_ACTIVITY_KIND_KERNEL where start>={t0} union all select start,end from CUPTI_ACTIVITY_KIND_MEMCPY where start>={t0} union all select start,end from CUPTI_ACTIVITY_KIND_MEMSET where start>={t0}")
act.sort()
# window end: last activity end
tend=max(e for s,e in act)
# union busy
busy=0;cs,ce=act[0]
for s,e in act[1:]:
    if s>ce: busy+=ce-cs; cs,ce=s,e
    else: ce=max(ce,e)
busy+=ce-cs
wall=tend-t0
n=int(sys.argv[2]) if len(sys.argv)>2 else len(gl)
print(f"graph launches={n} window_ms={wall/1e6:.1f} wall/token_ms={wall/n/1e6:.3f} gpu_busy_ms={busy/1e6:.1f} busy/token_ms={busy/n/1e6:.3f}")
print(f"host_share=(wall-busy)/wall={(wall-busy)/wall*100:.3f}%")
kb=q(f"select sum(end-start),count(*) from CUPTI_ACTIVITY_KIND_KERNEL where start>={t0}")[0]
print(f"kernel_sum_ms={kb[0]/1e6:.1f} kernels={kb[1]} kernels/token={kb[1]/n:.0f}")
# gaps >0
gaps=[];pe=None
for s,e in act:
    if pe is not None and s>pe: gaps.append(s-pe)
    pe=max(pe,e) if pe else e
print(f"gap_total_ms={sum(gaps)/1e6:.2f} gaps={len(gaps)} gaps_per_token={len(gaps)/n:.1f} gap_mean_us={S.mean(gaps)/1e3 if gaps else 0:.2f}")
# API durations in window
for pat in ["cudaGraphLaunch","cudaMemcpy_","cudaMemcpyAsync","cudaEventSynchronize","cudaStreamSynchronize","cudaLaunchKernel","cudaEventRecord"]:
    r=q(f"select count(*),sum(end-start),avg(end-start),max(end-start) from CUPTI_ACTIVITY_KIND_RUNTIME r join StringIds s on s.id=r.nameId where s.value like '{pat}%' and r.start>={t0}")[0]
    if r[0]: print(f"{pat}: n={r[0]} total_ms={r[1]/1e6:.2f} per_token_us={r[1]/n/1e3:.1f} avg_us={r[2]/1e3:.1f} max_us={r[3]/1e3:.1f}")
# per-token launch interval
iv=[gl[i+1][0]-gl[i][0] for i in range(len(gl)-1)]
print(f"launch_interval_ms median={S.median(iv)/1e6:.3f} min={min(iv)/1e6:.3f} max={max(iv)/1e6:.3f}")
# between end of GPU work token i and graph launch of token i+1 : gap
big=[g for g in gaps if g>=5000]
print(f"gaps>=5us: n={len(big)} total_ms={sum(big)/1e6:.2f} per_token_us={sum(big)/n/1e3:.1f}  -> host-caused share={sum(big)/wall*100:.3f}%")
sm=[g for g in gaps if g<5000]
print(f"gaps<5us (in-graph kernel boundaries): n={len(sm)} total_ms={sum(sm)/1e6:.2f} share={sum(sm)/wall*100:.3f}%")
print("largest gaps us:",[round(g/1e3,1) for g in sorted(gaps)[-6:]])
