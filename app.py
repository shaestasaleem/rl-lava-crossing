"""Lava Crossing | SARSA and Q-Learning lab. Run with streamlit run app.py."""
import json
import random
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(page_title="Lava Crossing | RL Lab", page_icon="🤖", layout="wide")
ROWS, COLS = 5, 12
START, GOAL = 48, 59
LAVA = set(range(49, 59))
MOVES = [(-1,0), (0,1), (1,0), (0,-1)]
NAMES = ["SARSA", "Q-Learning"]
COLORS = ["#007e76", "#6347cd"]
SEEDS = [42, 43, 44, 45, 46]
EPISODES, LIMIT = 3000, 300
ALPHA, GAMMA, EPSILON = 0.15, 1.0, 0.1
CHECKS = [0, 10, 50, 200, 1000, EPISODES]

def step(state, action):
    row, col = divmod(state, COLS)
    dr, dc = MOVES[action]
    row = min(ROWS-1, max(0, row+dr))
    col = min(COLS-1, max(0, col+dc))
    dest = row * COLS + col
    if dest in LAVA:
        return START, -100, False
    return dest, -1, dest == GOAL

assert step(START, 1) == (START, -100, False)
assert step(START, 3) == (START, -1, False)
assert step(47, 2) == (GOAL, -1, True)

# %%
def choose(values, rng, epsilon):
    if rng.random() < epsilon:
        return rng.randrange(4)
    best = max(values)
    return rng.choice([i for i,v in enumerate(values) if v == best])

def train(method, seed, alpha, gamma, epsilon):
    rng = random.Random(seed)
    q = [[0.0]*4 for _ in range(ROWS*COLS)]
    history, snapshots = [], {0: np.array(q)}
    for episode in range(1, EPISODES+1):
        s, total, falls = START, 0, 0
        a = choose(q[s], rng, epsilon)
        for t in range(1, LIMIT+1):
            ns, reward, done = step(s,a)
            total += reward
            falls += int(reward == -100)
            target = reward
            if not done:
                na = choose(q[ns], rng, epsilon)
                future = q[ns][na] if method == "SARSA" else max(q[ns])
                target += gamma * future
            q[s][a] += alpha * (target - q[s][a])
            if done:
                break
            s, a = ns, na
        history.append([total, t, falls, int(done)])
        if episode in CHECKS:
            snapshots[episode] = np.array(q)
    return np.array(history), snapshots

def replay(q, epsilon=0, seed=0):
    # Freeze the policy. Greedy ties use the first maximum in U,R,D,L order.
    rng = random.Random(seed)
    s, total, falls = START, 0, 0
    path = [s]
    policy = q.argmax(axis=1).tolist()
    for t in range(1,LIMIT+1):
        a = rng.randrange(4) if rng.random() < epsilon else policy[s]
        s, reward, done = step(s,a)
        path.append(s)
        total += reward
        falls += int(reward == -100)
        if done:
            break
    return path, [total, t, falls, int(done)]

# %%

GAME = r"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Lava Crossing • RL Lab</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f5f9;color:#182139;font:15px system-ui,sans-serif}main{max-width:1400px;margin:auto;padding:14px}header,.bar,.row,section{display:flex;align-items:center;gap:12px;flex-wrap:wrap}header,.row{justify-content:space-between}
h1,h2,p{margin:0}h1{font-size:clamp(30px,4vw,46px);letter-spacing:-2px}h2{font-size:21px;letter-spacing:-.6px}small,b,label{font-size:12px;font-weight:700}small{letter-spacing:2px;color:#515d77}p{color:#58647b;line-height:1.6;margin:6px 0}button,select{background:white;color:#182139;border:1px solid #d8deea;border-radius:9px;padding:10px;font:600 14px system-ui;cursor:pointer}button:hover,select:hover{border-color:#506185}#play{background:#192641;color:white;min-width:104px}.bar{margin:20px 0;gap:9px}label{display:flex;align-items:center;gap:6px}article,aside,details{background:white;border:1px solid #dfe3ef;border-radius:18px;padding:19px;min-width:0}article{flex:1 1 340px;border-top:4px solid var(--c)}article h2{color:var(--c)}.pill{background:#eff2f8;border-radius:18px;padding:5px 11px}svg{display:block;width:100%;margin:14px 0}.scores{display:flex;justify-content:space-between;font-size:13px;color:#58647b}.scores strong{display:block;font-size:24px;color:#192641}.info{font:12px monospace;color:#53617d;margin-top:12px;min-height:28px}aside,details{margin-top:16px}summary{cursor:pointer;font-weight:650}table{width:100%;border-collapse:collapse;font-size:14px}td,th{text-align:right;padding:9px 4px;border-bottom:1px solid #eef0f6}td:first-child,th:first-child{text-align:left}.legend{display:flex;gap:14px;margin-top:10px}#plot{margin:0}#pad{display:none} @media(max-width:600px){article,aside{padding:12px}table{font-size:11px}.bar{gap:6px}button,select{padding:8px}#plot{min-height:145px}}
</style>
<main>
<header><div><small>REINFORCEMENT LEARNING &nbsp; / &nbsp; GAME LAB</small><h1>Lava Crossing</h1></div>
<select id="mode" aria-label="Game mode"><option>Compare agents</option><option>Play against Q-Learning</option><option>Play against SARSA</option></select></header>
<p>Guide the rover from S to the green flag. Each move costs 1 point. Lava costs 100 points and sends you back to S.</p>
<div class="bar"><button id="play">▶ Play</button><button id="step">Step</button><button id="reset">↺ Reset</button>
<label>Episode <select id="ep"></select></label><label>Speed <select id="speed"><option value="800">0.5×</option><option selected value="400">1×</option><option value="160">2.5×</option></select></label>
<label>View <select id="view"><option>Route</option><option>Policy</option><option>Q heatmap</option></select></label><label><input id="noise" type="checkbox">10% random actions</label></div>
<div id="pad">Use arrow keys or tap to move both players one turn. <button data-a="3">←</button> <button data-a="0">↑</button> <button data-a="2">↓</button> <button data-a="1">→</button></div>
<section id="cards"></section>
<p id="note"></p>
<details><summary>How to read the game</summary><p>Episode selects a frozen checkpoint from seed 42. Episode 0 starts with all Q-values at zero. Ties use up, right, down, left in that order, so an early agent may stay against a wall. Reset starts a fresh trial. With randomness enabled, agents share the same random action events.</p><p>Policy arrows show the highest-valued action. In the heatmap, darker cells have a higher best Q-value within each board. Hover or tap a safe cell to inspect all four values. The charts and tests in the other tabs use the full experiment.</p></details>
</main>
<script>
const data=__DATA__, $=id=>document.getElementById(id), colors=['#007e76','#6347cd'],names=['SARSA','Q-Learning'];
let players,timer=null,turn=0;
for(let n of Object.keys(data.models[0]))$('ep').add(new Option(n,n,true,true));
function pause(){clearInterval(timer);timer=null;$('play').textContent='▶ Play'}
function reset(){
 pause();turn=0;
 let m=$('mode').selectedIndex;
 players=(m?[-1,m===1?1:0]:[0,1]).map(i=>({i,s:48,score:0,falls:0,path:[48],q:i<0?null:data.models[i][$('ep').value],color:i<0?'#1762ac':colors[i]}));
 $('pad').style.display=m?'block':'none';
 $('play').hidden=$('step').hidden=$('speed').parentElement.hidden=!!m;
 $('cards').innerHTML=players.map((p,j)=>`<article style="--c:${p.color}"><div class="row"><h2>${names[p.i]||'You'}</h2><b class="pill" id="flag${j}"></b></div><svg viewBox="0 0 600 250" id="board${j}"></svg><div class="scores" id="score${j}"></div><div class="info" id="info${j}"></div></article>`).join('');
 draw()
}
const X=s=>s%12*50+25,Y=s=>Math.floor(s/12)*50+25,best=q=>q.indexOf(Math.max(...q));
function draw(){
 players.forEach((p,j)=>{
 let svg=$('board'+j),v=$('view').selectedIndex,html='',lo=p.q?Math.min(...p.q.map(q=>Math.max(...q))):0;
 for(let s=0;s<60;s++){
 let lava=s>48&&s<59,x=X(s),y=Y(s),q=p.q?.[s],heat=q&&v===2,level=heat?1-Math.max(...q)/(lo||-1):0;
 let bg=lava?'#ffcfad':s===59?'#bef1ce':heat?p.color:'#e9eef6';
 html+=`<g data-s="${s}" transform="translate(${x},${y})"><rect x="-23" y="-23" width="46" height="46" rx="7" fill="${bg}" opacity="${heat&&!lava&&s!==59 ? .15+.85*level:1}"/>`;
 if(lava)html+='<path fill="#ed5a2c" d="M-15 12L-7 -8L0 1L7 -13L16 12Z"/><path fill="#ffed94" d="M-6 12L1 4L7 12Z"/>';
 else if(s===59)html+='<path stroke="#126343" stroke-width="3" d="M-8 15V-15"/><path fill="#148454" d="M-7 -15L15 -6L-7 1Z"/>';
 else html+=`<text text-anchor="middle" y="6" font-size="${heat?15:22}" fill="${heat&&level>.52?'white':'#52627d'}">${heat?Math.max(...q).toFixed(1):q&&v===1?'↑→↓←'[best(q)]:s===48?'S':''}</text>`;
 html+='</g>'
 }
 if(!v||!p.q)html+=`<polyline points="${p.path.map(s=>X(s)+','+Y(s)).join(' ')}" fill="none" stroke="${p.color}" opacity=".63" stroke-width="6" stroke-linejoin="round" stroke-linecap="round" pointer-events="none"/>`;
 html+=`<g transform="translate(${X(p.s)},${Y(p.s)})" pointer-events="none"><rect x="-19" y="-16" width="38" height="32" rx="11" fill="${p.color}" stroke="white" stroke-width="2"/><rect x="-13" y="-9" width="26" height="16" rx="7" fill="#14233b"/><circle cx="-6" cy="-1" r="3" fill="white"/><circle cx="6" cy="-1" r="3" fill="white"/><path d="M-5 11H5" stroke="white" stroke-width="2"/></g>`;
 svg.innerHTML=html;
 function inspect(s){$('info'+j).textContent=p.q?'State '+s+'  '+p.q[s].map((a,k)=>'↑→↓←'[k]+a.toFixed(2)).join('  '):'Your turn • arrow keys or touch controls'}
 svg.onpointerover=svg.onclick=e=>{let s=Number(e.target.closest('g')?.dataset.s);if(s<=48)inspect(s)};
 svg.onpointerleave=()=>inspect(p.s);inspect(p.s);
 $('flag'+j).textContent=p.s===59?'Goal reached':turn>=300?'Time limit':p.fell?'Lava • reset':turn?'In play':'Ready';
 $('score'+j).innerHTML=['Moves','Return','Falls'].map((k,i)=>`<div>${k}<strong>${[p.path.length-1,p.score,p.falls][i]}</strong></div>`).join('')
 });
 $('note').textContent='Checkpoint '+$('ep').value+' / 3000   ·   Seed 42   ·   Turn '+turn+' / 300   ·   '+['Trail shows the route taken.','Arrows show greedy actions.','Darker cells have higher best Q-values.'][$('view').selectedIndex]
}
function tick(human){
 if(turn>=300||players.every(p=>p.s===59))return;
 turn++;
 let random=$('noise').checked&&Math.random()<.1?Math.floor(Math.random()*4):null;
 for(let p of players){
 if(p.s===59)continue;
 let a=p.q?(random??best(p.q[p.s])):human;
 let r=Math.floor(p.s/12)+[-1,0,1,0][a],c=p.s%12+[0,1,0,-1][a];
 let dest=Math.max(0,Math.min(4,r))*12+Math.max(0,Math.min(11,c));
 p.fell=dest>48&&dest<59;p.falls+=Number(p.fell);p.score-=p.fell?100:1;p.s=p.fell?48:dest;p.path.push(p.s)
 }
 draw();if(turn>=300||players.every(p=>p.s===59))pause()
}
$('play').onclick=()=>{if(timer)return pause();if(turn>=300||players.every(p=>p.s===59))reset();timer=setInterval(tick,+$('speed').value);$('play').textContent='Ⅱ Pause'};
$('step').onclick=()=>{pause();tick()};$('reset').onclick=reset;
$('speed').onchange=()=>{if(timer){pause();$('play').click()}};
for(let k of ['ep','noise','mode'])$(k).onchange=reset;
$('view').onchange=draw;document.querySelectorAll('select').forEach(s=>s.addEventListener('change',()=>s.blur()));
document.querySelectorAll('[data-a]').forEach(b=>b.onclick=()=>tick(+b.dataset.a));
document.onkeydown=e=>{let a=['ArrowUp','ArrowRight','ArrowDown','ArrowLeft'].indexOf(e.key);if(a>=0&&$('mode').selectedIndex&&e.target.tagName!=='SELECT'){e.preventDefault();tick(a)}};
reset();</script></html>"""

@st.cache_data(max_entries=6, show_spinner=False)
def experiment(alpha, gamma, epsilon):
    tables, history, tests = [], [], []
    progress = st.progress(0, text="Preparing five matched training runs…")
    for i, method in enumerate(NAMES):
        scores = {0.0: [], 0.1: []}
        runs = []
        for j, seed in enumerate(SEEDS):
            progress.progress((5*i+j)/10, text=f"Training {method} · seed {seed} · {EPISODES:,} episodes")
            h, checkpoints = train(method, seed, alpha, gamma, epsilon)
            runs.append(h)
            if j == 0:
                tables.append({str(k):v.tolist() for k,v in checkpoints.items()})
            for noise, trials in scores.items():
                trials.extend(replay(checkpoints[EPISODES], noise, 10000*seed+t)[1]
                              for t in range(100))
        history.append(np.stack(runs))
        for noise,trials in scores.items():
            reward, moves, falls, success = np.mean(trials,axis=0)
            tests.append([method, f"{noise:.0%}", reward, moves, falls, success*100])
    progress.empty()
    return tables, np.stack(history), pd.DataFrame(tests, columns=[
        "Agent","Random actions","Return","Moves","Falls","Goal (%)"])

with st.sidebar:
    st.header("Training settings")
    st.caption("Both agents train on the same five seeds, 42–46.")
    with st.form("settings"):
        alpha = st.slider("Learning rate · α",0.05,0.50,ALPHA,0.05)
        gamma = st.slider("Discount · γ",0.80,1.00,GAMMA,0.01)
        epsilon = st.slider("Exploration · ε",0.01,0.30,EPSILON,0.01)
        apply = st.form_submit_button("Train both agents",type="primary",width="stretch")
    st.caption("3,000 episodes per seed · 300 moves per trial. Repeated settings reuse cached results.")
    st.markdown("**Lab challenge**")
    st.write("Can you reach the flag in 13 moves? Try the human mode, then compare the agents with random actions enabled.")
if apply or "params" not in st.session_state:
    st.session_state.params = (alpha, gamma, epsilon)
params = st.session_state.params
st.title("SARSA vs Q-Learning")
st.caption(f"Intelligent Game Agent  /  α {params[0]:.2f}   ·   γ {params[1]:.2f}   ·   ε {params[2]:.2f}")
tables, history, results = experiment(*params)
arena, curves, evaluation, explorer = st.tabs(["Play & compare","Training curves","Test results","Q-tables"])
with arena:
    html = GAME.replace("__DATA__",json.dumps({"models":tables}))
    components.html(html,height=725,scrolling=True)
    st.download_button("Download offline game",html,"Lava_Crossing.html","text/html")
with curves:
    st.subheader("How did the agents learn?")
    st.caption("Each point averages 50 consecutive episodes across five seeds. A return closer to zero is better.")
    metrics = ["Return","Moves","Falls","Goal rate (%)"]
    means = history.reshape(2,5,60,50,4).mean(axis=(1,3))
    means[:,:,3] *= 100
    for k, col in enumerate([*st.columns(2),*st.columns(2)]):
        frame = pd.DataFrame(means[:,:,k].T, index=range(50,3001,50),columns=NAMES)
        frame.index.name = "Episode"
        with col:
            st.markdown(f"**{metrics[k]}**")
            st.line_chart(frame,color=COLORS,height=235,x_label="Episode")
    index = pd.MultiIndex.from_product([NAMES, SEEDS, range(1,EPISODES+1)],names=["Agent","Seed","Episode"])
    raw = pd.DataFrame(history.reshape(-1,4),index=index,columns=["Return","Moves","Falls","Goal"])
    st.download_button("Download all training episodes",raw.to_csv(),"training.csv","text/csv")
with evaluation:
    st.subheader("Performance after training")
    st.caption("500 trials per row · 100 per trained model. With 0% random actions the same greedy route repeats for each model.")
    mode = st.radio("Test condition",["0%","10%"],index=1,horizontal=True)
    selected = results[results["Random actions"]==mode]
    for col, (_, row) in zip(st.columns(2),selected.iterrows()):
        col.metric(row["Agent"]+" · mean return",f"{row['Return']:.2f}")
        col.write(f"{row['Moves']:.2f} moves · {row['Falls']:.3f} falls per trial")
    st.dataframe(results.round(3),hide_index=True,width="stretch")
    st.write("A fall sends the rover back to the start. Both agents can reach the flag even when their penalties differ. Each fall costs 99 additional points beyond the usual move cost.")
    st.download_button("Download test results",results.to_csv(index=False),"evaluation.csv","text/csv")
with explorer:
    st.subheader("What does the rover know?")
    a,b = st.columns(2)
    method = a.selectbox("Agent",NAMES)
    ep = b.selectbox("Training episode",CHECKS,index=len(CHECKS)-1)
    q = np.array(tables[NAMES.index(method)][str(ep)])
    frame = pd.DataFrame(q[:49],columns=["Up","Right","Down","Left"])
    frame.index.name = "State"
    frame["Greedy move"] = frame.idxmax(axis=1)
    st.caption("Seed 42 · state = 12 × row + column, starting at zero. State 48 is the start. Lava and the goal have no decisions. Ties use the first maximum.")
    st.dataframe(frame.round(3),width="stretch")
    st.download_button("Download Q-values",frame.to_csv(),f"{method}_{ep}.csv","text/csv")
    st.markdown("**SARSA** uses the next action actually chosen by the exploration policy.")
    st.latex(r"y=r+\gamma Q(s',a')")
    st.markdown("**Q-Learning** uses the highest estimated value in the next state.")
    st.latex(r"y=r+\gamma\max_a Q(s',a)")
    st.caption("Both use y = r at the goal. The 300-step cutoff truncates a trial without making the last state terminal.")
