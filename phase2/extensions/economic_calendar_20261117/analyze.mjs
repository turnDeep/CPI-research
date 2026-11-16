// Diagnostic only. Run from any directory: node analyze.mjs
import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
function analyzeCalendar(series,targetCSV,protocol){
 const assert=(x,m)=>{if(!x)throw Error(m);};
 const parseCSV=s=>{let lines=s.trim().split(/\r?\n/).map(l=>l.split(",")),h=lines.shift();return lines.map(v=>Object.fromEntries(h.map((k,i)=>[k,v[i]])));};
 const monthIndex=d=>Number(d.slice(0,4))*12+Number(d.slice(5,7))-1;
 const shift=(d,n)=>{let i=monthIndex(d)+n,y=Math.floor(i/12),m=i-y*12+1;return `${y}-${String(m).padStart(2,"0")}-01`;};
 const finite=x=>typeof x==="number"&&Number.isFinite(x);
 const pearson=(a,b)=>{if(a.length<3)return null;let am=a.reduce((s,x)=>s+x,0)/a.length,bm=b.reduce((s,x)=>s+x,0)/b.length,ab=0,aa=0,bb=0;for(let i=0;i<a.length;i++){ab+=(a[i]-am)*(b[i]-bm);aa+=(a[i]-am)**2;bb+=(b[i]-bm)**2;}return aa>0&&bb>0?ab/Math.sqrt(aa*bb):null;};
 const ranks=a=>{let o=a.map((x,i)=>({x,i})).sort((a,b)=>a.x-b.x),r=[];for(let i=0;i<o.length;){let j=i+1;while(j<o.length&&o[j].x===o[i].x)j++;for(let k=i;k<j;k++)r[o[k].i]=(i+j-1)/2+1;i=j;}return r;};
 assert(Math.abs(pearson([1,2,3],[3,2,1])+1)<1e-12,"pearson test");
 assert(JSON.stringify(ranks([5,1,5]))===JSON.stringify([2.5,1,2.5]),"ties test");
 assert(shift("2020-01-01",-1)==="2019-12-01","calendar shift test");
 const all=parseCSV(targetCSV),oos=all.filter(r=>r.in_oos78==="True");assert(oos.length===78,"target n");
 const target=oos.map(r=>({date:r.month.slice(0,7)+"-01",core:Number(r.y_core_first),headline:Number(r.y_headline_first),e27:Number(r.e27),pred:Number(r.pred_0027_core)}));
 for(let r of target)assert(Math.abs(r.core-r.pred-r.e27)<1e-10,"residual identity");
 const rmse=Math.sqrt(target.reduce((s,r)=>s+r.e27*r.e27,0)/target.length);assert(Math.abs(rmse-0.1497227502092502)<1e-12,"baseline replication");
 const tm=new Map(target.map(r=>[r.date,r])),quarters=[];
 for(let y=2020;y<=2026;y++)for(let m of [1,4,7,10]){let date=`${y}-${String(m).padStart(2,"0")}-01`,rr=[0,1,2].map(i=>tm.get(shift(date,i)));if(rr.every(Boolean))quarters.push({date,core:100*(rr.reduce((p,r)=>p*(1+r.core/100),1)-1),headline:100*(rr.reduce((p,r)=>p*(1+r.headline/100),1)-1)});}
 let results=[],aligned=[],checks=[],skipped=[];
 for(let [id,s] of Object.entries(series)){
  let frequency=s.header.match(/L16: Frequency\s*\|\s*([^\n]+)/)?.[1]||"unknown";
  let step=frequency==="Quarterly"?3:1,raw=new Map();
  for(let [date,value] of s.rows){assert(/^\d{4}-\d{2}-\d{2}$/.test(date),"date format");assert(!raw.has(date),"duplicate date "+id);assert(value===null||finite(value),"numeric "+id);raw.set(date,value);}
  let gaps=[];if(frequency==="Monthly"||frequency==="Quarterly")for(let i=1;i<s.rows.length;i++)if(monthIndex(s.rows[i][0])-monthIndex(s.rows[i-1][0])!==step)gaps.push([s.rows[i-1][0],s.rows[i][0]]);
  checks.push({series_id:id,frequency,rows:s.rows.length,nulls:s.rows.filter(r=>r[1]===null).length,first:s.rows[0]?.[0]||null,last:s.rows.at(-1)?.[0]||null,gaps});
  if(frequency!=="Monthly"&&frequency!=="Quarterly"){skipped.push({id,reason:"weekly history insufficient; no monthly aggregation"});continue;}
  let transforms=protocol.level_and_change_ids.includes(id)?["level","change1"]:id==="ADPMNUSNERSA"?["change_thousands"]:id==="BOPGSTB"?["change_billions"]:["pct_change"];
  for(let transform of transforms){
   let f=new Map();for(let [date,x] of raw){let prev=raw.get(shift(date,-step)),v=null;if(finite(x)){if(transform==="level")v=x;else if(finite(prev)){if(transform==="pct_change"&&prev>0)v=100*(x/prev-1);if(transform==="change1")v=x-prev;if(transform==="change_thousands")v=(x-prev)/1000;if(transform==="change_billions")v=(x-prev)/1000;}}if(finite(v))f.set(date,v);}
   for(let lag of (step===3?protocol.quarterly_lags:protocol.monthly_lags)){
    let targets=step===3?quarters:target;
    for(let name of (step===3?["headline","core"]:["headline","core","e27"])){
     let pairs=[];for(let t of targets){let xd=shift(t.date,-lag*step),x=f.get(xd);if(finite(x)&&finite(t[name]))pairs.push({series_id:id,frequency,transform,lag,target:name,target_date:t.date,feature_reference_date:xd,x,y:t[name],diagnostic_only:true});}
     if(pairs.length<protocol.minimum_pairs){skipped.push({id,transform,lag,target:name,n:pairs.length,reason:"fewer than 24 matched reference periods"});continue;}
     aligned.push(...pairs);
     let a=pairs.map(p=>p.x),b=pairs.map(p=>p.y),loo=pairs.map((_,i)=>pearson(a.filter((_,j)=>i!==j),b.filter((_,j)=>i!==j))).filter(finite);
     let early=pairs.filter(p=>p.target_date<"2023-01-01"),late=pairs.filter(p=>p.target_date>="2023-01-01");
     results.push({series_id:id,frequency,transform,lag,target:name,n:pairs.length,pearson:pearson(a,b),spearman:pearson(ranks(a),ranks(b)),early_n:early.length,early_r:pearson(early.map(p=>p.x),early.map(p=>p.y)),late_n:late.length,late_r:pearson(late.map(p=>p.x),late.map(p=>p.y)),loo_min:Math.min(...loo),loo_max:Math.max(...loo),diagnostic_only:true});
    }
   }
  }
 }
 return {results,aligned,checks,skipped,baseline_rmse:rmse,quarterly_n:quarters.length,protocol};
}
const here=path.dirname(fileURLToPath(import.meta.url));
const root=path.resolve(here,'../../..');
const manifest=JSON.parse(fs.readFileSync(path.join(here,'manifest.json'),'utf8'));
const protocol=JSON.parse(fs.readFileSync(path.join(here,'protocol.json'),'utf8'));
const series={};
for(const m of manifest.series){const text=fs.readFileSync(path.join(root,m.path),'utf8');const rows=text.trim().split(/\r?\n/).slice(1).map(l=>{const[d,v]=l.split(',');return[d,v===''?null:Number(v)];});series[m.series_id]={header:m.header_for_reproduction,rows};}
const result=analyzeCalendar(series,fs.readFileSync(path.join(here,'targets_snapshot.csv'),'utf8'),protocol);
const csv=(rows,keys)=>keys.join(",")+"\n"+rows.map(r=>keys.map(k=>{const v=r[k];return v===null||v===undefined?"":JSON.stringify(typeof v==="object"?JSON.stringify(v):v).replace(/^"(.*)"$/s,(_,x)=>'"'+x.replaceAll('\\"','""')+'"');}).join(",")).join("\n")+"\n";
const regenerated=csv(result.results,Object.keys(result.results[0]));
if(regenerated!==fs.readFileSync(path.join(here,'correlations.csv'),'utf8'))throw Error('Saved correlations differ');
fs.writeFileSync(path.join(here,'aligned_pairs.local.csv'),csv(result.aligned,Object.keys(result.aligned[0])));
console.log(JSON.stringify({result_rows:result.results.length,baseline_rmse:result.baseline_rmse,matched:true}));
