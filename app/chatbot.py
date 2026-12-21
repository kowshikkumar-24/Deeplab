import re
import time
import requests
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

OLLAMA = "http://localhost:11434/api/chat"
MODELS = {"llama": "llama3.1:8b", "deepseek": "deepseek-r1:8b"}
# DeepSeek "thinks" first, so it needs many more tokens than Llama to reach its answer
MAX_TOKENS = {"llama": 400, "deepseek": 1500}
MAX_HISTORY = 10          # keep only the last 10 messages so the context never overflows

app = FastAPI(title="DeepLab Local LLM Chatbot")
histories = {}            # session_id -> list of messages
timings = []              # response-time log


class ChatRequest(BaseModel):
    session_id: str = "default"
    model: str = "llama"                       # "llama" or "deepseek"
    message: str
    system_prompt: str = "You are a helpful business assistant."


def strip_think(text: str) -> str:
    """Remove DeepSeek's <think>...</think> block (and an unfinished one)."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = re.sub(r"<think>.*", "", text, flags=re.S)
    return text.strip()


@app.post("/chat")
def chat(req: ChatRequest):
    if req.model not in MODELS:
        raise HTTPException(400, f"model must be one of {list(MODELS)}")
    history = histories.setdefault(req.session_id, [])
    history.append({"role": "user", "content": req.message})
    messages = [{"role": "system", "content": req.system_prompt}] + history[-MAX_HISTORY:]

    start = time.time()
    try:
        r = requests.post(OLLAMA, json={
            "model": MODELS[req.model], "messages": messages, "stream": False,
            "options": {"temperature": 0.3, "num_ctx": 4096,
                        "num_predict": MAX_TOKENS[req.model]},
        }, timeout=1800)
        r.raise_for_status()
        data = r.json()
        reply = strip_think(data["message"]["content"])
        prompt_tokens = data.get("prompt_eval_count", 0) or 0
        answer_tokens = data.get("eval_count", 0) or 0
        eval_s = (data.get("eval_duration", 0) or 0) / 1e9
        speed = round(answer_tokens / eval_s, 1) if eval_s else 0
    except requests.exceptions.ConnectionError:
        history.pop()
        raise HTTPException(503, "Ollama is not running. Start it and try again.")
    except requests.exceptions.Timeout:
        history.pop()
        raise HTTPException(504, "The model took too long to respond.")
    except Exception as e:
        history.pop()
        raise HTTPException(500, f"Unexpected error: {e}")

    if not reply:
        reply = "(The model did not finish its answer. Please try again or ask a shorter question.)"
    elapsed = round(time.time() - start, 2)
    history.append({"role": "assistant", "content": reply})
    timings.append({"model": req.model, "seconds": elapsed,
                    "tokens": prompt_tokens + answer_tokens})
    return {"reply": reply, "model": MODELS[req.model], "response_seconds": elapsed,
            "prompt_tokens": prompt_tokens, "answer_tokens": answer_tokens,
            "total_tokens": prompt_tokens + answer_tokens, "tokens_per_sec": speed}


@app.get("/history/{session_id}")
def get_history(session_id: str):
    return histories.get(session_id, [])


@app.delete("/history/{session_id}")
def clear_history(session_id: str):
    histories.pop(session_id, None)
    return {"cleared": session_id}


@app.get("/stats")
def stats():
    out = {}
    for m in MODELS:
        rows = [x for x in timings if x["model"] == m]
        t = [x["seconds"] for x in rows]
        k = [x["tokens"] for x in rows]
        out[m] = {"requests": len(t),
                  "avg_seconds": round(sum(t) / len(t), 2) if t else None,
                  "avg_tokens": round(sum(k) / len(k)) if k else None}
    return out


PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>DeepLab Chatbot</title>
<style>
:root{--bg:#faf9f5;--card:#fff;--ink:#1f1e1d;--mute:#6b6a67;--line:#e8e6df;--llama:#3b6fd4;--deep:#1f9d78;--chip:#f3f1ea}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font-family:"Segoe UI",system-ui,-apple-system,Arial,sans-serif;line-height:1.55}
.wrap{max-width:1280px;margin:0 auto;padding:22px 18px 40px}
header{display:flex;align-items:center;gap:12px;margin-bottom:16px}
.logo{width:36px;height:36px;border-radius:10px;background:var(--ink);color:#fff;display:grid;place-items:center;font-weight:600}
h1{font-size:20px;margin:0;font-weight:600}
.sub{font-size:13px;color:var(--mute)}
.composer{background:var(--card);border:1px solid var(--line);border-radius:18px;padding:12px 14px;box-shadow:0 2px 10px rgba(0,0,0,.04)}
.composer textarea#msg{width:100%;border:0;outline:0;resize:none;font:inherit;font-size:16px;background:transparent;min-height:28px;max-height:160px}
.crow{display:flex;align-items:center;gap:10px;margin-top:8px;flex-wrap:wrap}
details{flex:1;min-width:220px;font-size:13px;color:var(--mute)}
details summary{cursor:pointer;user-select:none}
details textarea{width:100%;margin-top:6px;border:1px solid var(--line);border-radius:10px;padding:8px 10px;font:inherit;font-size:13px;resize:vertical;background:var(--bg)}
.ghost{border:1px solid var(--line);background:transparent;color:var(--mute);border-radius:10px;padding:8px 14px;font:inherit;font-size:14px;cursor:pointer}
.ghost:hover{background:var(--chip)}
.par{display:flex;align-items:center;gap:6px;font-size:13px;color:var(--mute);cursor:pointer;user-select:none}
.send{border:0;background:var(--ink);color:#fff;border-radius:12px;padding:9px 18px;font:inherit;font-size:14px;font-weight:600;cursor:pointer}
.send:disabled{opacity:.45;cursor:default}
.cols{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-top:18px}
.panel{background:var(--card);border:1px solid var(--line);border-radius:18px;overflow:hidden;box-shadow:0 2px 10px rgba(0,0,0,.04)}
.ph{display:flex;align-items:center;gap:10px;padding:12px 16px;border-bottom:1px solid var(--line)}
.av{width:30px;height:30px;border-radius:50%;display:grid;place-items:center;color:#fff;font-weight:600;font-size:14px;flex:none}
.llama .av{background:var(--llama)}.deep .av{background:var(--deep)}
.ph b{font-size:15px}.ph span{font-size:12px;color:var(--mute);margin-left:auto}
.chat{height:460px;overflow:auto;padding:16px;scroll-behavior:smooth}
.empty{color:var(--mute);font-size:14px;text-align:center;margin-top:150px}
.u{display:flex;justify-content:flex-end;margin:6px 0 14px}
.u div{background:var(--chip);padding:9px 14px;border-radius:16px 16px 4px 16px;max-width:85%;white-space:pre-wrap}
.a{display:flex;gap:10px;margin:6px 0 4px}
.a .av{width:26px;height:26px;font-size:12px;margin-top:2px}
.a .body{min-width:0;flex:1}
.a .txt{font-size:15px}
.txt p{margin:0 0 10px}.txt ul,.txt ol{margin:0 0 10px;padding-left:22px}.txt li{margin:2px 0}
.txt h3,.txt h4{margin:12px 0 6px;font-size:15px}
.txt code{background:var(--chip);padding:1px 5px;border-radius:5px;font-size:13px}
.txt pre{background:var(--chip);padding:10px 12px;border-radius:10px;overflow:auto;font-size:13px}
.chips{display:flex;gap:6px;flex-wrap:wrap;margin:4px 0 16px 36px}
.chip{font-size:12px;color:var(--mute);background:var(--chip);border-radius:999px;padding:3px 10px}
.err{color:#b00020}
.dots{display:inline-flex;gap:4px;padding:8px 0}
.dots i{width:7px;height:7px;border-radius:50%;background:var(--mute);opacity:.35;animation:b 1.2s infinite}
.dots i:nth-child(2){animation-delay:.2s}.dots i:nth-child(3){animation-delay:.4s}
@keyframes b{0%,80%,100%{opacity:.25}40%{opacity:1}}
.note{font-size:12px;color:var(--mute);margin:0 0 8px 36px}
.foot{padding:10px 16px;border-top:1px solid var(--line);font-size:12px;color:var(--mute);background:var(--bg)}
@media(max-width:820px){.cols{grid-template-columns:1fr}.chat{height:380px}}
</style></head><body>
<div class="wrap">
<header><div class="logo">D</div><div><h1>DeepLab Local LLM Chatbot</h1><div class="sub">One prompt, two local models. Compare Llama and DeepSeek side by side.</div></div></header>

<div class="composer">
 <textarea id="msg" rows="1" placeholder="Ask anything... (Enter to send, Shift+Enter for a new line)"></textarea>
 <div class="crow">
  <details><summary>System prompt (applies to both models)</summary>
   <textarea id="sys" rows="2">You are a helpful business assistant.</textarea></details>
  <label class="par"><input type="checkbox" id="par" checked> Run both at the same time</label>
  <button class="ghost" id="clr">Clear chats</button>
  <button class="send" id="send">Send to both</button>
 </div>
</div>

<div class="cols">
 <div class="panel llama"><div class="ph"><div class="av">L</div><b>Llama 3.1 8B</b><span>llama3.1:8b</span></div>
  <div class="chat" id="c-llama"><div class="empty">Llama's answer will appear here</div></div><div class="foot" id="s-llama"></div></div>
 <div class="panel deep"><div class="ph"><div class="av">D</div><b>DeepSeek-R1 8B</b><span>deepseek-r1:8b</span></div>
  <div class="chat" id="c-deepseek"><div class="empty">DeepSeek's answer will appear here</div></div><div class="foot" id="s-deepseek"></div></div>
</div>
</div>

<script>
const KEYS=['llama','deepseek'];
const INIT={llama:'L',deepseek:'D'};
const NAME={llama:"Llama's",deepseek:"DeepSeek's"};
const sys=document.getElementById('sys'),msg=document.getElementById('msg'),send=document.getElementById('send');

function esc(t){return t.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;')}
function inl(t){
 return t.replace(/`([^`]+)`/g,'<code>$1</code>')
  .replace(/\*\*([^*]+)\*\*/g,'<strong>$1</strong>')
  .replace(/(^|[^*])\*([^*\s][^*]*)\*/g,'$1<em>$2</em>');
}
function md(src){
 const lines=esc(src).replace(/\r/g,'').split('\n');
 let out='',list=null,para=[],code=null;
 const endP=()=>{if(para.length){out+='<p>'+inl(para.join('<br>'))+'</p>';para=[]}};
 const endL=()=>{if(list){out+='</'+list+'>';list=null}};
 for(const raw of lines){
  if(raw.trim().startsWith('```')){
   if(code===null){endP();endL();code=[]}else{out+='<pre><code>'+code.join('\n')+'</code></pre>';code=null}
   continue}
  if(code!==null){code.push(raw);continue}
  const ul=raw.match(/^\s*[*+\-]\s+(.*)$/),ol=raw.match(/^\s*\d+[.)]\s+(.*)$/),h=raw.match(/^\s*#{1,4}\s+(.*)$/);
  if(ul||ol){endP();const want=ul?'ul':'ol';
   if(list!==want){endL();out+='<'+want+'>';list=want}
   out+='<li>'+inl((ul||ol)[1])+'</li>';continue}
  endL();
  if(h){endP();out+='<h3>'+inl(h[1])+'</h3>';continue}
  if(!raw.trim()){endP();continue}
  para.push(raw);
 }
 if(code!==null)out+='<pre><code>'+code.join('\n')+'</code></pre>';
 endP();endL();return out;
}

function box(k){return document.getElementById('c-'+k)}
function clearEmpty(k){const e=box(k).querySelector('.empty');if(e)e.remove()}
function scroll(k){box(k).scrollTop=box(k).scrollHeight}
function addUser(k,t){clearEmpty(k);const d=document.createElement('div');d.className='u';const i=document.createElement('div');i.textContent=t;d.appendChild(i);box(k).appendChild(d);scroll(k)}
function addAnswer(k,html,isErr){
 const d=document.createElement('div');d.className='a';
 d.innerHTML='<div class="av">'+INIT[k]+'</div><div class="body"><div class="txt'+(isErr?' err':'')+'">'+html+'</div></div>';
 box(k).appendChild(d);scroll(k);return d}
function addChips(k,items){
 const c=document.createElement('div');c.className='chips';
 items.forEach(t=>{const s=document.createElement('span');s.className='chip';s.textContent=t;c.appendChild(s)});
 box(k).appendChild(c);scroll(k)}

async function ask(k,text,slow){
 const w=addAnswer(k,'<span class="dots"><i></i><i></i><i></i></span>');
 if(slow){const n=document.createElement('div');n.className='note';n.textContent='DeepSeek thinks first, so this can take 1-3 minutes on CPU.';w.querySelector('.body').appendChild(n)}
 try{
  const r=await fetch('/chat',{method:'POST',headers:{'Content-Type':'application/json'},
   body:JSON.stringify({session_id:'web-'+k,model:k,message:text,system_prompt:sys.value})});
  const j=await r.json();w.remove();
  if(!r.ok){addAnswer(k,esc('Error: '+j.detail),true)}
  else{addAnswer(k,md(j.reply));
   addChips(k,['Time taken: '+j.response_seconds+' s','Tokens used: '+j.total_tokens+' (prompt '+j.prompt_tokens+' + answer '+j.answer_tokens+')','Speed: '+j.tokens_per_sec+' tokens/s'])}
 }catch(e){w.remove();addAnswer(k,'Could not reach the server.',true)}
}
async function stats(){const s=await (await fetch('/stats')).json();
 KEYS.forEach(k=>document.getElementById('s-'+k).textContent='Average: '+(s[k].avg_seconds??'-')+' s  |  '+(s[k].avg_tokens??'-')+' tokens  |  '+s[k].requests+' requests')}
async function go(){
 const t=msg.value.trim();if(!t||send.disabled)return;
 msg.value='';grow();send.disabled=true;
 KEYS.forEach(k=>addUser(k,t));
 if(document.getElementById('par').checked){
  await Promise.all([ask('llama',t,false),ask('deepseek',t,true)]);
 }else{
  await ask('llama',t,false);
  await ask('deepseek',t,true);
 }
 send.disabled=false;stats();msg.focus();
}
function grow(){msg.style.height='auto';msg.style.height=Math.min(msg.scrollHeight,160)+'px'}
send.onclick=go;
msg.addEventListener('input',grow);
msg.addEventListener('keydown',e=>{if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();go()}});
document.getElementById('clr').onclick=async()=>{
 for(const k of KEYS){await fetch('/history/web-'+k,{method:'DELETE'});
  box(k).innerHTML='<div class="empty">'+NAME[k]+' answer will appear here</div>'}};
stats();
</script></body></html>
"""


@app.get("/", response_class=HTMLResponse)
def home():
    return PAGE
