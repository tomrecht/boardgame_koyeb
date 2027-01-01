/* Two versions of agent.js from sealed positions of owner's sum7 games, the side
   holding the seal BEHIND in the match's last game (a draw loses it), same dice.
     ORT_NODE=<dir with onnxruntime-node> node lab/fort/fort_ab.js <shard> <nShards> <reps> out.jsonl [oldRef] [newRef]
   then python3 lab/fort/fort_ab_sum.py "out*.jsonl". Opponents: 'agent', and 'wait'
   (passes while all its pieces are sealed, calls the draw). Plays one position per
   game (clock = 2); a playout ends as 'same' if the clock resets before the two
   versions have chosen differently. Resumable. */
const R=require('path').join(__dirname,'..','..')+'/';const fs=require('fs'),cp=require('child_process');
const ort=require((process.env.ORT_NODE||'/home/user/node_ort')+'/node_modules/onnxruntime-node');const c0=ort.InferenceSession.create.bind(ort.InferenceSession);ort.InferenceSession.create=f=>c0(f,{intraOpNumThreads:1,interOpNumThreads:1});const {loadNet,W}=require(R+'lab/eg_net.js');const {engineFrom}=require(R+'lab/eg_common.js');const Mod=require('module');
const mk=(src,n)=>{const m=new Mod(R+n);m.filename=R+n;m.paths=Mod._nodeModulePaths(R);m._compile(src,R+n);return m.exports;};
const [,,sh,n,reps,out,OLD='8b51dc0',NEW='HEAD']=process.argv;
const git=r=>cp.execSync('git -C '+R+' show '+r+':agent.js',{maxBuffer:1e8}).toString();
const AG={old:mk(git(OLD),'a_old.js'),new:mk(git(NEW),'a_new.js')};const A=AG.new;

function rng(seed){return()=>{seed|=0;seed=seed+0x6D2B79F5|0;let t=Math.imul(seed^seed>>>15,1|seed);t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296;}}
const other=s=>s==='white'?'black':'white';
(async()=>{const net=await loadNet('sum7');
const rows=fs.readFileSync(__dirname+'/sealed_sum7.jsonl','utf8').trim().split('\n').map(JSON.parse).filter(r=>r.n===2);
const done=new Set();if(fs.existsSync(out))for(const l of fs.readFileSync(out,'utf8').split('\n'))try{const x=JSON.parse(l);done.add([x.pos,x.behind,x.opp,x.k].join());}catch(e){}
const pick=(e,ag,stake)=>{const p=e.currentPlayer;const mv=e.getValidMoves();return mv.length?AG[ag].selectMovePair(e,W,mv,p,{difficulty:1,drawStake:stake,snapshot:g=>g.snapshot(),score:s=>net.score(s,p)}):null;};
const key=p=>JSON.stringify(p);
async function play(r,behind,opp,seed,arm){const rand=rng(seed);const e=engineFrom(net.sd,r.state);const roll=()=>{e.dice=[0,0].map(()=>({value:1+Math.floor(rand()*6),used:false}));};roll();e.firstMove=null;let div=false,t=0;
 for(;t<200;t++){const me=e.currentPlayer;let pair;
  if(me===behind){const press=e.clockAfterTurn()>=3;pair=await pick(e,arm,-1);
   if(press&&!div&&arm==='new'){if(key(await pick(e,'old',-1))!==key(pair))div=true;}}
  else{const mv=e.getValidMoves();
   if(mv.some(A.isDraw))return{res:'draw',m:0,t,div};
   if(opp==='wait'&&mv.some(A.isPass)&&e.pieces.every(q=>q.player!==me||q.rack==='saved'||e.pieceSealed(q)))pair=null;
   else pair=await pick(e,'new',1);}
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
