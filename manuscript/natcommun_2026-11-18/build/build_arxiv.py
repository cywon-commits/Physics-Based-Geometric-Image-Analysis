import re, os, shutil, subprocess
src='/home/claude/work/manuscript_v2/nc'; out='/home/claude/work/arxiv/PBGIA_arXiv'
shutil.rmtree(out,ignore_errors=True); os.makedirs(out+'/figures')
m=open(f'{src}/nc_main.tex').read(); s=open(f'{src}/nc_si.tex').read()

def strip_comments(t):
    o=[]
    for ln in t.split('\n'):
        mm=re.search(r'(?<!\\)%',ln)
        if mm is None: o.append(ln); continue
        if ln[:mm.start()].strip()=='' : continue   # full-line comment
        o.append(ln[:mm.start()+1])                  # keep % (line-join semantics)
    return re.sub(r'\n{3,}','\n\n','\n'.join(o))

def _incs(x): return re.findall(r'includegraphics(?:\[[^\]]*\])?\{figures/([^}]*)\.pdf\}',x)
figmap={}
for n,k in enumerate(_incs(m),1): figmap[k]='Fig%d'%n
for n,k in enumerate(_incs(s),1): figmap[k]='SupplementaryFig%d'%n

# ---- main: preamble edits
pre,body=m.split('\\begin{document}',1)
body,_=body.rsplit('\\end{document}',1)
pre=pre.replace('\\usepackage{lineno}\n','').replace('\\linenumbers\n','')
pre=pre.replace('\\usepackage{xr-hyper}\n','').replace('\\externaldocument[S-]{nc_si}\n','')
pre=pre.replace('\\usepackage{booktabs,tabularx,array}','\\usepackage{booktabs,tabularx,array}\n\\usepackage{placeins}\n\\usepackage{enumitem}\n\\usepackage{titlesec}')
assert 'lineno' not in pre and 'externaldocument' not in pre
simacros=r'''\newcommand{\Ham}{\mathcal H}
'''
pre=pre.replace('\\renewcommand{\\figurename}{Fig.}', simacros+'\\renewcommand{\\figurename}{Fig.}')
pre=pre.replace('\\renewcommand{\\figurename}{Fig.}','\\renewcommand{\\topfraction}{0.9}\\renewcommand{\\bottomfraction}{0.8}\\renewcommand{\\textfraction}{0.07}\\renewcommand{\\floatpagefraction}{0.8}\\setcounter{topnumber}{3}\\setcounter{totalnumber}{4}\n\\renewcommand{\\figurename}{Fig.}')
body=body.replace('\\begin{figure}[t]','\\begin{figure}[tbp]').replace('\\begin{table}[t]','\\begin{table}[tbp]')
pre=re.sub(r'^% Nature Communications.*\n','% arXiv version: main text followed by the Supplementary Information.\n',pre)


# ---- arXiv-only: no Zenodo archive yet (journal source keeps these boxes)
_old1=' and will be archived at \\fillin{Zenodo DOI}.'
_old2=re.search(r'\\begin\{authorbox\}\n\(1\) Create a Zenodo.*?\\end\{authorbox\}\n',body,re.S)
_old3=' \nunder release tag \\fillin{tag} (archive DOI \\fillin{Zenodo DOI}).'
assert body.count(_old1)==1 and _old2 and body.count(_old3)==1
body=body.replace(_old1,'.').replace(_old2.group(0),'').replace(_old3,'.')
# ---- SI body
sb=s.split('\\maketitle',1)[1]
sb=sb.rsplit('\\end{document}',1)[0]
sb=sb.replace('\\clearpage\n\\bibliographystyle{unsrtnat}\n\\bibliography{refs}','')
assert '\\bibliography' not in sb
labels=set(re.findall(r'\\label\{([^}]*)\}',s))
sb=re.sub(r'\\label\{([^}]*)\}',lambda x:'\\label{S-'+x.group(1)+'}',sb)
sb=re.sub(r'\\(ref|eqref)\{([^}]*)\}',lambda x:'\\%s{%s}'%(x.group(1),('S-'+x.group(2)) if x.group(2) in labels else x.group(2)),sb)
mainlab={1:'fig:concept',2:'fig:wall',3:'fig:metric',4:'fig:bench',5:'fig:defects',6:'fig:topology',7:'fig:magnetic'}
assert [re.search(r'\\label\{(fig:[^}]*)\}',x).group(1) for x in re.findall(r'\\begin\{figure\}.*?\\end\{figure\}',m,re.S)]==[mainlab[k] for k in range(1,8)]
sb,nmt=re.subn(r'([Mm]ain-text Figs?\.~)(\d)(?!\d)',lambda x:x.group(1)+'\\ref{%s}'%mainlab[int(x.group(2))],sb)
print('main-text refs converted:',nmt)
# citations: superscript style
sb=re.sub(r'([Rr]efs?\.)~\\cite\{',r'\1~\\citenum{',sb)
sb=re.sub(r'[ ~]+\\cite\{',r'\\cite{',sb)
sitoc=r'''
\clearpage
\setcounter{section}{0}\setcounter{subsection}{0}\setcounter{figure}{0}\setcounter{table}{0}\setcounter{equation}{0}
\renewcommand{\thesection}{\arabic{section}}
\renewcommand{\theHsection}{S\arabic{section}}
\renewcommand{\theHfigure}{S\arabic{figure}}
\renewcommand{\theHtable}{S\arabic{table}}
\renewcommand{\theequation}{S\arabic{equation}}
\renewcommand{\theHequation}{S\arabic{equation}}
\renewcommand{\figurename}{Supplementary Fig.}
\renewcommand{\tablename}{Supplementary Table}
\titleformat{\section}{\large\bfseries}{Supplementary Note \thesection:}{0.5em}{}
\begin{center}
{\LARGE\bfseries Supplementary Information\par}
\vspace{0.5em}
{\large Reading image geometry and topology from the magnetization a binary image induces\par}
\vspace{0.3em}
{\normalsize Changyeon Won\par}
\end{center}
\vspace{1em}
'''
doc=pre+'\\begin{document}'+body.rstrip()+'\n'+sitoc+sb.strip()+'\n\n\\end{document}\n'
for k,v in figmap.items():
    doc=doc.replace('figures/%s.pdf'%k,'figures/%s.pdf'%v)
    shutil.copy(f'{src}/figures/{k}.pdf',f'{out}/figures/{v}.pdf')
assert not re.search(r'figures/Fig(A|\d+_)',doc)
doc=strip_comments(doc)
open(f'{out}/PBGIA_arXiv.tex','w').write('\\pdfoutput=1\n'+doc)
shutil.copy(f'{src}/refs.bib',f'{out}/refs.bib')
