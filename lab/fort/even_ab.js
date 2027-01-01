/* Does the wall-breaking rule help when a draw is worth 0 (not only when it loses
   the match)? Same positions as fort_ab.js. old = the agent as shipped with
   drawValue 0; new = the same, but from 3 rounds on the clock the side holding a
   seal picks as if a draw lost (unless it would call the draw). Same dice; judge
   by points (m), draw = 0.
     ORT_NODE=<dir> node lab/fort/even_ab.js <shard> <nShards> <reps> out.jsonl
   then fort_ab_sum.py. */
const R=require('path').join(__dirname,'..','..')+'/';const fs=require('fs');
const ort=require((process.env.ORT_NODE||'/home/user/node_ort')+'/node_modules/onnxruntime-node');const c0=ort.InferenceSession.create.bind(ort.InferenceSession);ort.InferenceSession.create=f=>c0(f,{intraOpNumThreads:1,interOpNumThreads:1});const {loadNet,W}=require(R+'lab/eg_net.js');const {engineFrom}=require(R+'lab/eg_common.js');
const [,,sh,n,reps,out]=process.argv;
const A=require(R+'agent.js');

function rng(seed){return()=>{seed|=0;seed=seed+0x6D2B79F5|0;let t=Math.imul(seed^seed>>>15,1|seed);t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296;}}
const other=s=>s==='white'?'black':'white';
(async()=>{const net=await loadNet('sum7');
const rows=fs.readFileSync(__dirname+'/sealed_sum7.jsonl','utf8').trim().split('\n').map(JSON.parse).filter(r=>r.n===2);
const done=new Set();if(fs.existsSync(out))for(const l of fs.readFileSync(out,'utf8').split('\n'))try{const x=JSON.parse(l);done.add([x.pos,x.behind,x.opp,x.k].join());}catch(e){}
const pick0=(e,o)=>{const p=e.currentPlayer;const mv=e.getValidMoves();return mv.length?A.selectMovePair(e,W,mv,p,{difficulty:1,...o,snapshot:g=>g.snapshot(),score:s=>net.score(s,p)}):null;};
const plain=e=>pick0(e,{drawValue:0});
const arms={old:plain,new:async e=>{const a=await plain(e);if(!a||a.some(A.isDraw)||e.clockAfterTurn()<3||!e.pieces.some(q=>q.player!==e.currentPlayer&&e.pieceSealed(q)))return a;return pick0(e,{drawStake:-1});}};
const key=p=>JSON.stringify(p);
async function play(r,behind,opp,seed,arm){const rand=rng(seed);const e=engineFrom(net.sd,r.state);const roll=()=>{e.dice=[0,0].map(()=>({value:1+Math.floor(rand()*6),used:false}));};roll();e.firstMove=null;let div=false,t=0;
 for(;t<200;t++){const me=e.currentPlayer;let pair;
  if(me===behind){const press=e.clockAfterTurn()>=3;pair=await arms[arm](e);
   if(press&&!div&&arm==='new'){if(key(await plain(e))!==key(pair))div=true;}
   if(pair&&pair.some(A.isDraw))return{res:'draw',m:0,t,div};}
  else{const mv=e.getValidMoves();
   if(opp==='wait'&&mv.some(A.isDraw))return{res:'draw',m:0,t,div};
   if(opp==='wait'&&mv.some(A.isPass)&&e.pieces.every(q=>q.player!==me||q.rack==='saved'||e.pieceSealed(q)))pair=null;
   else pair=await plain(e);
   if(pair&&pair.some(A.isDraw))return{res:'draw',m:0,t,div};}
  if(pair)for(const m of pair)if(!A.isPass(m))e.applyMove(m,false);
  const[w,s]=e.checkGameOver();if(w)return{res:w===behind?'win':'loss',m:w===behind?s:-s,t,div};
  e.switchTurn();e.updateNoSaveCounter();if(arm==='new'&&!div&&e.sealStart<0)return{res:'same',m:0,t,div};e.stages.white=e.getGameStage('white');e.stages.black=e.getGameStage('black');roll();}
 return{res:'cap',m:0,t,div};}
let job=0;
for(let k=0;k<+reps;k++)for(let i=0;i<rows.length;i++){const r=rows[i];const bs=r.sealed.length?r.sealed.map(other):['white','black'];
 for(const behind of bs)for(const opp of['agent','wait']){if(job++%+n!==+sh)continue;if(done.has([i,behind,opp,k].join()))continue;
  const seed=Number.parseInt(r.game.slice(0,8),16)+7919*k+(behind==='white'?0:104729);
  const nw=await play(r,behind,opp,seed,'new');const od=nw.div?await play(r,behind,opp,seed,'old'):nw;
  fs.appendFileSync(out,JSON.stringify({pos:i,g:r.game.slice(0,8),sealed:r.sealed.join('+'),behind,opp,k,div:nw.div,new:nw,old:od})+'\n');}}
console.log('finished',sh);})();
