import os,re,shutil,subprocess
out='/home/claude/out/PBGIA_NatCommun_submission'; os.chdir(out)
for n in ('PBGIA_main','PBGIA_SI'):
    t=open(n+'.tex').read(); b=open(n+'.bbl').read()
    a='\\bibliographystyle{unsrtnat}\n\\bibliography{PBGIA_refs}'; assert t.count(a)==1
    open(n+'.tex','w').write(t.replace(a,b.strip()))
for f in ('PBGIA_main.bbl','PBGIA_SI.bbl','PBGIA_refs.bib'): os.remove(f)
for k in range(3):
    for n in ('PBGIA_SI','PBGIA_main'): r=subprocess.run(['pdflatex','-interaction=nonstopmode',n],capture_output=True,text=True)
for n in ('PBGIA_main','PBGIA_SI'):
    lg=open(n+'.log',errors='ignore').read(); print(n,'undefined:',lg.count('undefined'),re.findall(r'Output written.*',lg))
for f in os.listdir('.'):
    if f.split('.')[-1] in ('aux','log','out','blg','toc'): os.remove(f)
