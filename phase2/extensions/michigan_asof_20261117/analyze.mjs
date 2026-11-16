// Diagnostic only; no baseline adoption. Run: node analyze.mjs
import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
function runMichigan(records,targetCSV){
const assert=(x,m)=>{if(!x)throw Error(m);},mean=x=>x.reduce((s,v)=>s+v,0)/x.length;
const lines=targetCSV.trim().split(/\r?\n/).map(x=>x.split(",")),headers=lines.shift(),targets=lines.map(a=>Object.fromEntries(headers.map((h,i)=>[h,a[i]]))).filter(r=>r.in_oos78==="True");
const shift=(d,k)=>{let i=Number(d.slice(0,4))*12+Number(d.slice(5,7))-1+k;return `${Math.floor(i/12)}-${String(i%12+1).padStart(2,"0")}-01`;};
const recordsMap=new Map(records.map(r=>[r.observation_date,r]));assert(recordsMap.size===records.length,"duplicate report");let rows=[];
for(const t of targets){const d=shift(t.month,-1),r=recordsMap.get(d),e=Number(t.e27),pred=Number(t.pred_0027_core),y=Number(t.y_core_first);assert(Math.abs(y-pred-e)<1e-10,"residual");const eligible=!!r&&r.conservative_available_date<t.origin_date;const x=eligible?r.x:null;
const training=rows.filter(p=>p.eligible&&p.cpi_release_date<t.origin_date&&p.month<t.month);
let num=training.reduce((s,p)=>s+p.x*p.e27,0),den=training.reduce((s,p)=>s+p.x*p.x,0),active=eligible&&training.length>=24&&den>0,beta=active?num/den:0,z=active?beta*x:0;
rows.push({month:t.month,observation_date:t.month+"-01",origin_date:t.origin_date,cpi_release_date:t.cpi_release_date,feature_reference_date:d,report_date:r?.report_date,available_date:r?.conservative_available_date,availability_margin_days:r?(Date.parse(t.origin_date)-Date.parse(r.conservative_available_date))/86400000:null,eligible,feature_value:r?.value,feature_previous_value:r?.previous_value_same_report,x,train_n:training.length,train_last_month:training.at(-1)?.month||null,training_max_release_date:training.length?training.map(p=>p.cpi_release_date).sort().at(-1):null,beta,active,z,pred27:pred,y,e27:e,pred_corrected:pred+z,e_corrected:e-z,delta_squared_loss:(e-z)**2-e**2,source_url:r?.report_url});}
const corr=(x,y)=>{const ax=mean(x),ay=mean(y);let cov=0,xx=0,yy=0;for(let i=0;i<x.length;i++){cov+=(x[i]-ax)*(y[i]-ay);xx+=(x[i]-ax)**2;yy+=(y[i]-ay)**2;}return cov/Math.sqrt(xx*yy);};
const lg=z=>{const c=[676.5203681218851,-1259.1392167224028,771.32342877765313,-176.61502916214059,12.507343278686905,-0.13857109526572012,9.9843695780195716e-6,1.5056327351493116e-7];if(z<.5)return Math.log(Math.PI)-Math.log(Math.sin(Math.PI*z))-lg(1-z);z--;let x=.99999999999980993;for(let i=0;i<c.length;i++)x+=c[i]/(z+i+1);let t=z+c.length-.5;return .5*Math.log(2*Math.PI)+(z+.5)*Math.log(t)-t+Math.log(x);};
const pval=(t,df)=>{const end=Math.abs(t);if(end===0)return 1;const n=10000,h=end/n,c=Math.exp(lg((df+1)/2)-lg(df/2))/Math.sqrt(df*Math.PI),f=x=>c*Math.pow(1+x*x/df,-(df+1)/2);let sum=f(0)+f(end);for(let i=1;i<n;i++)sum+=(i%2?4:2)*f(i*h);return Math.max(0,Math.min(1,1-2*sum*h/3));};
assert(Math.abs(pval(1,1)-.5)<1e-10,"t distribution test");
const stats=rr=>{if(!rr.length)return null;const d=rr.map(r=>r.delta_squared_loss),dm=mean(d),sd=Math.sqrt(d.reduce((s,v)=>s+(v-dm)**2,0)/(d.length-1)),t=sd>0?dm/(sd/Math.sqrt(d.length)):0;return {n:rr.length,active_n:rr.filter(r=>r.active).length,baseline_rmse:Math.sqrt(mean(rr.map(r=>r.e27**2))),corrected_rmse:Math.sqrt(mean(rr.map(r=>r.e_corrected**2))),delta_mse:dm,paired_t:t,paired_p_two_sided:pval(t,rr.length-1),mean_z2:mean(rr.map(r=>r.z*r.z)),minus2_mean_ez:-2*mean(rr.map(r=>r.e27*r.z)),improved_months:d.filter(v=>v<0).length,worsened_months:d.filter(v=>v>0).length};};
assert(rows.length===78,"78 months");const all=stats(rows);assert(Math.abs(all.baseline_rmse-.1497227502092502)<1e-12,"baseline RMSE");
for(const r of rows){assert(Math.abs(r.delta_squared_loss-(r.z*r.z-2*r.e27*r.z))<1e-12,"loss identity");if(r.active)assert(r.training_max_release_date<r.origin_date&&r.train_last_month<r.month,"train gate");}
const eligible=rows.filter(r=>r.eligible);
return{rows,summary:{all,active:stats(rows.filter(r=>r.active)),early2020_2022:stats(rows.filter(r=>r.month<"2023-01")),late2023_on:stats(rows.filter(r=>r.month>="2023-01")),yearly:Object.fromEntries([...new Set(rows.map(r=>r.month.slice(0,4)))].map(y=>[y,stats(rows.filter(r=>r.month.startsWith(y)))])),eligible_n:eligible.length,min_availability_margin_days:Math.min(...eligible.map(r=>r.availability_margin_days)),residual_correlation:corr(eligible.map(r=>r.x),eligible.map(r=>r.e27)),first_active_month:rows.find(r=>r.active)?.month,beta_min:Math.min(...rows.filter(r=>r.active).map(r=>r.beta)),beta_max:Math.max(...rows.filter(r=>r.active).map(r=>r.beta))}};}
const here=path.dirname(fileURLToPath(import.meta.url));
const records=JSON.parse(fs.readFileSync(path.join(here,'release_snapshots.json'),'utf8')).release_records;
const targets=fs.readFileSync(path.join(here,'targets_snapshot.csv'),'utf8');
const result=runMichigan(records,targets);
const csv=(rows,keys)=>keys.join(",")+"\n"+rows.map(r=>keys.map(k=>{const v=r[k];return v===null||v===undefined?"":JSON.stringify(typeof v==="object"?JSON.stringify(v):v).replace(/^"(.*)"$/s,(_,x)=>'"'+x.replaceAll('\\"','""')+'"');}).join(",")).join("\n")+"\n";
if(csv(result.rows,Object.keys(result.rows[0]))!==fs.readFileSync(path.join(here,'monthly_predictions.csv'),'utf8'))throw Error('Saved predictions differ');
const saved=JSON.parse(fs.readFileSync(path.join(here,'results.json'),'utf8'));
if(Math.abs(saved.all.corrected_rmse-result.summary.all.corrected_rmse)>1e-12)throw Error('RMSE differs');
console.log(JSON.stringify(result.summary,null,2));
