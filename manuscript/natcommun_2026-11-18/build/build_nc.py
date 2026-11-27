import re, os, shutil, subprocess
src='/home/claude/work/manuscript_v2/nc'; out='/home/claude/out/PBGIA_NatCommun_submission'
shutil.rmtree(out,ignore_errors=True); os.makedirs(out+'/figures')
def strip_comments(t):
    o=[]
    for ln in t.split('\n'):
        mm=re.search(r'(?<!\\)%',ln)
        if mm is None: o.append(ln); continue
        if ln[:mm.start()].strip()=='': continue
        o.append(ln[:mm.start()+1])
    return re.sub(r'\n{3,}','\n\n','\n'.join(o))
m=open(f'{src}/nc_main.tex').read(); s=open(f'{src}/nc_si.tex').read()
inc=lambda x: re.findall(r'includegraphics(?:\[[^\]]*\])?\{figures/([^}]*)\.pdf\}',x)
fm={k:'Fig%d'%n for n,k in enumerate(inc(m),1)}; fs={k:'SupplementaryFig%d'%n for n,k in enumerate(inc(s),1)}
for d,t,name in ((fm,m,'PBGIA_main'),(fs,s,'PBGIA_SI')):
    for k,v in d.items():
        t=t.replace('figures/%s.pdf'%k,'figures/%s.pdf'%v); shutil.copy(f'{src}/figures/{k}.pdf',f'{out}/figures/{v}.pdf')
    t=t.replace('\\externaldocument[S-]{nc_si}','\\externaldocument[S-]{PBGIA_SI}').replace('\\bibliography{refs}','\\bibliography{PBGIA_refs}')
    open(f'{out}/{name}.tex','w').write(strip_comments(t))
shutil.copy(f'{src}/refs.bib',f'{out}/PBGIA_refs.bib')
os.chdir(out)
for n in ('PBGIA_SI','PBGIA_main','PBGIA_SI','PBGIA_main'):
    subprocess.run(['pdflatex','-interaction=nonstopmode',n],capture_output=True)
    subprocess.run(['bibtex',n],capture_output=True)
for n in ('PBGIA_SI','PBGIA_main'):
    subprocess.run(['pdflatex','-interaction=nonstopmode',n],capture_output=True)
for f in os.listdir('.'):
    if f.split('.')[-1] in ('aux','log','out','blg'): os.remove(f)
print(sorted(os.listdir('.')))
