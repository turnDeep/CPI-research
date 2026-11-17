"""Retrieve official historical final reports, retaining PDF hashes and text evidence."""
import concurrent.futures as cf
import csv, datetime as dt, hashlib, json, pathlib, re, subprocess
ROOT=pathlib.Path(__file__).resolve().parent
RAW=ROOT/'raw'; RAW.mkdir(exist_ok=True)
HOST='https://data.sca.isr.umich.edu/'
MONTHS='January February March April May June July August September October November December'.split()
def fetch(url,path):
    if not path.exists():
        subprocess.run(['curl','-fsSL','--retry','2','--max-time','40',url,'-o',str(path)],check=True)
    return path.read_bytes()
def listing(year):
    url=HOST+f'reports.php?year={year}'
    data=fetch(url,RAW/f'index_{year}.html').decode()
    found=[]
    for doc,title in re.findall(r'href="fetchdoc.php\?docid=(\d+)"[^>]*>([^<]+)</a>',data):
        for m,name in enumerate(MONTHS,1):
            if title.strip()==name+' Final Results':
                date=f'{year}-{m:02d}-01'
                if '2007-12-01'<=date<='2019-11-01':found.append((date,doc,url))
    return found
def parse(task):
    date,doc,index_url=task;url=HOST+'fetchdoc.php?docid='+doc
    path=RAW/(date[:7]+'_'+doc+'.pdf')
    record=dict(observation_date=date,report_url=url,index_url=index_url,docid=doc)
    try:
        data=fetch(url,path);record['sha256']=hashlib.sha256(data).hexdigest()
        assert data.startswith(b'%PDF'), 'not PDF'
        tx=path.with_suffix('.txt')
        subprocess.run(['pdftotext','-layout',str(path),str(tx)],check=True)
        text=tx.read_text();lines=text.splitlines()
        dates=re.findall(r'('+'|'.join(MONTHS)+r')\s*(\d{1,2}),?\s+(20\d\d)', '\n'.join(lines[:5]))
        assert len(set(dates))==1, f'unclear report date: {dates}'
        name,day,year=dates[0];report=dt.date(int(year),MONTHS.index(name)+1,int(day))
        obs=dt.date.fromisoformat(date)
        assert -1<=(report-obs).days<=40, 'report date outside expected month'
        candidates=[l for l in lines if re.search(r'Index\s+of\s+Consumer\s+Sentiment',l,re.I)]
        nums=[];line=''
        for l in candidates:
            vals=[float(n) for n in re.findall(r'\d+\.\d+',l)]
            if len(vals)==13:nums=vals;line=l;break
        assert len(nums)==13, f'expected 13 monthly sentiment values: {candidates}'
        record.update(report_date=report.isoformat(),conservative_available_date=(report+dt.timedelta(days=28)).isoformat(),value=nums[-1],previous_value_same_report=nums[-2],x=nums[-1]-nums[-2],table_values=nums,source_numeric_line=line.strip(),source_header='\n'.join(lines[:8]).strip(),status='parsed')
    except Exception as e:record.update(status='needs_review',error=str(e))
    return record
if __name__=='__main__':
    with cf.ThreadPoolExecutor(max_workers=6) as ex:
        jobs=sum(list(ex.map(listing,range(2007,2020))),[])
    assert len({j[0] for j in jobs})==len(jobs), 'duplicate final reports'
    print('Reports discovered:',len(jobs),flush=True)
    records=[]
    with cf.ThreadPoolExecutor(max_workers=6) as ex:
        for i,r in enumerate(ex.map(parse,sorted(jobs)),1):
            records.append(r)
            if i%12==0:print('Retrieved',i,'/',len(jobs),flush=True)
    out=dict(retrieved_date=dt.date.today().isoformat(),source_policy='Official historical PDFs as currently hosted; historical upload timestamps not verified. Same-report difference, never consecutive releases difference.',release_records=records)
    (ROOT/'release_snapshots.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
    fields=['observation_date','report_date','conservative_available_date','value','previous_value_same_report','x','report_url','sha256','status','error']
    with (ROOT/'release_snapshots.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(records)
    print('Needs review:',[(r['observation_date'],r.get('error')) for r in records if r['status']!='parsed'],flush=True)
