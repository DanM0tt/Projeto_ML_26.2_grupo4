"""Uso: python scripts/pdf_para_csv.py <arquivo.pdf> <saida.csv> <n_blocos_de_colunas>
   (clientes: 4 blocos | pedidos: 1 bloco)
Reconstroi CSV a partir dos PDFs da Praso (tabela larga quebrada em grupos de colunas por pagina)."""
import sys, csv, pymupdf
def page_rows(p):
    rows={}
    for t in p.get_texttrace():
        s=''.join(chr(c[0]) for c in t['chars'])
        rows.setdefault(round(t['bbox'][1]),[]).append((t['bbox'][0],s))
    return [sorted(rows[y]) for y in sorted(rows)]
def convert(path,out,ngroups):
    d=pymupdf.open(path); hdrs=[]
    for g in range(ngroups):
        h=page_rows(d[g])[0]; hdrs.append(([s for _,s in h],[x for x,_ in h]))
    cols=[n for names,_ in hdrs for n in names]
    allrows=[]
    for base in range(0,len(d),ngroups):
        chunk=None
        for g in range(ngroups):
            names,starts=hdrs[g]
            rows=page_rows(d[base+g])
            if base==0: rows=rows[1:]
            recs=[]
            for r in rows:
                rec={n:'' for n in names}
                for x,s in r:
                    i=max([k for k in range(len(starts)) if starts[k]-2<=x] or [0])
                    rec[names[i]]=(rec[names[i]]+' '+s).strip()
                recs.append(rec)
            if chunk is None: chunk=recs
            else:
                assert len(recs)==len(chunk),(base,g,len(recs),len(chunk))
                for a,b in zip(chunk,recs): a.update(b)
        allrows+=chunk
    with open(out,'w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=cols); w.writeheader(); w.writerows(allrows)
    print(out,len(allrows),cols)
convert(sys.argv[1],sys.argv[2],int(sys.argv[3]))
