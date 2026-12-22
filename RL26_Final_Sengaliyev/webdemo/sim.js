// Exact port of leadrl/env.py + baselines.script_policy (used by the page and by the node test)
const DAYS=14, ACT=["WAIT","MESSAGE","CALL","INVITE"];
const R_SALE=10, R_BLOCK=-1, COST=[0,-0.1,-0.3,-0.3];
const P_COOL_WAIT=0.25, P_CALM_WAIT=0.5, P_UP={1:0.25,2:0.55}, P_ANNOY={1:0.3,2:0.5,3:0.5};
const P_BLOCK={1:0.2,2:0.35,3:0.3}, P_SALE=[0.02,0.12,0.40], SALE_MULT=[1,0.7,0.4];
const P_FAIL_COOL=0.3, P_CHURN=[0.06,0.04,0.02], P_START=[0.5,0.35,0.15];
const enc=(d,I,A)=>(d*3+I)*3+A;
function rng(seed){let a=seed>>>0;return()=>{a|=0;a=a+0x6D2B79F5|0;let t=Math.imul(a^a>>>15,1|a);t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296;};}
function startLead(r){const u=r();const I=u<P_START[0]?0:(u<P_START[0]+P_START[1]?1:2);return {d:0,I,A:0,done:false,G:0,outcome:null,hist:[]};}
// one day: returns {r, outcome}; mutates s
function step(s,a,r){
  const d=s.d,I=s.I,A=s.A; let rew=COST[a];
  const rec={d,I,A,a};
  const finish=(I2,A2)=>{
    if(r()<P_CHURN[I2]){s.done=true;s.outcome="competitor";}
    else if(d+1>=DAYS){s.done=true;s.outcome="timeout";}
    else {s.d=d+1;}
    s.I=I2;s.A=A2;};
  if(a===0){
    const cool=I>0&&r()<P_COOL_WAIT, calm=A>0&&r()<P_CALM_WAIT;
    finish(I-(cool?1:0),A-(calm?1:0));
  } else if(A===2&&r()<P_BLOCK[a]){rew+=R_BLOCK;s.done=true;s.outcome="blocked";}
  else if(a===1||a===2){
    const up=I<2&&r()<P_UP[a], ann=A<2&&r()<P_ANNOY[a];
    finish(I+(up?1:0),A+(ann?1:0));
  } else {
    if(r()<P_SALE[I]*SALE_MULT[A]){rew+=R_SALE;s.done=true;s.outcome="sale";}
    else{const cool=I>0&&r()<P_FAIL_COOL, ann=A<2&&r()<P_ANNOY[3];finish(I-(cool?1:0),A+(ann?1:0));}
  }
  s.G+=rew; rec.r=rew; rec.outcome=s.outcome; s.hist.push(rec); return rec;
}
const SCRIPT={0:2,1:1,2:3,4:1,6:3,8:1,10:3,12:1};
const scriptPolicy=s=>SCRIPT[s.d]??0;
const makeAgent=Q=>s=>{const q=Q[enc(s.d,s.I,s.A)];let b=0;for(let i=1;i<4;i++)if(q[i]>q[b])b=i;return b;};
if(typeof module!=="undefined")module.exports={startLead,step,rng,scriptPolicy,makeAgent,enc,ACT,DAYS};
