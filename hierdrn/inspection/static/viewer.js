'use strict';
const $=id=>document.getElementById(id);
const state={meta:null,utterance:null,wave:null,wordId:0,phone:null,range:null,clipEnd:null,nextOffset:null,request:0,listRequest:0};
const fmt=(v,d=3)=>v===null||v===undefined?'—':Number(v).toFixed(d);
const el=(tag,text,cls)=>{const n=document.createElement(tag);if(text!==undefined)n.textContent=text;if(cls)n.className=cls;return n;};
async function api(path){const r=await fetch(path);const v=await r.json();if(!r.ok)throw new Error(v.error||r.statusText);return v;}
function notice(text,error=false){$('notice').textContent=text;$('notice').style.color=error?'#9b231c':'';}
async function list(append=false){
 const request=++state.listRequest;const q=new URLSearchParams({query:$('search').value,task:$('task').value,target:$('target').value,limit:200,offset:append?(state.nextOffset||0):0});
 try{const data=await api('/api/catalog?'+q);if(request!==state.listRequest)return;
  if(!append)$('results').replaceChildren();state.nextOffset=data.next_offset;$('more').classList.toggle('hidden',state.nextOffset===null);$('count').textContent=data.total.toLocaleString('vi-VN')+' từ';
  data.rows.forEach(r=>{const button=el('button',undefined,'result');button.dataset.id=r.utt_id;button.dataset.word=r.word_id;
   const top=el('div',undefined,'result-top');top.append(el('strong',r.word),el('span','|Δ| '+fmt(r.error===null?null:Math.abs(r.error)), 'error'));
   button.append(top,el('small',`${r.utt_id} · từ ${r.word_id} · nhãn ${r.targets[$('task').value]} → ${fmt(r.predictions[$('task').value],2)}`));
   button.addEventListener('click',()=>load(r.utt_id,r.word_id));$('results').append(button);
  });
  markResult();if(!state.utterance&&data.rows.length)await load(data.rows[0].utt_id,data.rows[0].word_id);
 }catch(e){notice(e.message,true);}
}
function markResult(){document.querySelectorAll('.result').forEach(n=>n.classList.toggle('active',state.utterance&&n.dataset.id===state.utterance.utt_id&&Number(n.dataset.word)===state.wordId));}
async function load(uid,wid){
 const request=++state.request;$('audio').pause();state.clipEnd=null;
 try{const [u,w]=await Promise.all([api('/api/utterance?id='+uid),api('/api/waveform?id='+uid)]);if(request!==state.request)return;
  state.utterance=u;state.wave=w;state.phone=null;$('audio').src='/api/audio?id='+uid;$('audio').playbackRate=Number($('speed').value);
  $('uttId').textContent='UTTERANCE '+u.utt_id;$('scope').textContent=u.prediction_scope+' · epoch '+(u.checkpoint_epoch??'chưa xác định');
  $('speaker').replaceChildren();const s=u.speaker;const sex={m:'Nam',f:'Nữ'}[s.gender]||s.gender||'chưa có';
  [`Speaker ${s.id||'chưa có'}`,`Tuổi: ${s.age||'chưa có'}`,`Giới tính: ${sex}`,`Tập gốc: ${u.original_partition}`,`${w.sample_rate.toLocaleString()} Hz · ${w.channels} kênh · ${fmt(w.duration,2)} s`].forEach(t=>$('speaker').append(el('span',t)));
  $('alignmentNote').textContent=u.alignment.valid?`Timing: forced alignment Kaldi, đã khớp thứ tự phoneme cơ sở. ${u.alignment.stress_label_differences} vị trí khác dấu stress giữa alignment và reference; không xem dấu alignment là stress người đọc. Click waveform để tua.`:'Không có timing hợp lệ: '+u.alignment.reason+'. Vẫn nghe được cả câu; không tự chia đoạn.';
  $('sentenceScores').textContent=JSON.stringify({targets:u.sentence_targets,experts:u.sentence_experts},null,2);
  $('rawJson').textContent=JSON.stringify(u,null,2);$('detail').classList.remove('hidden');$('empty').classList.add('hidden');selectWord(wid);
 }catch(e){notice('Không tải được câu: '+e.message,true);}
}
function selectWord(id){
 const u=state.utterance;const w=u.words.find(x=>x.word_id===id);if(!w)return;
 state.wordId=id;state.phone=null;state.range=w.timing;state.clipEnd=null;
 $('wordTitle').textContent=`${w.text} · word_id ${w.word_id}`;$('playWord').disabled=!w.timing;
 $('sentence').replaceChildren();for(const item of u.words){const b=el('button',item.text,'word-chip');b.classList.toggle('selected',item.word_id===id);b.classList.toggle('high-error',Math.abs(item.errors[$('task').value]||0)>=2);b.addEventListener('click',()=>selectWord(item.word_id));$('sentence').append(b);}
 const table=el('table',undefined,'scores-table'),head=el('tr');['Tác vụ','Nhãn thật','Dự đoán','Sai lệch','5 chuyên gia'].forEach(t=>head.append(el('th',t)));table.append(head);
 for(const h of ['accuracy','stress','total']){const row=el('tr');[h,fmt(w.targets[h],2),fmt(w.predictions[h]),fmt(w.errors[h]),w.experts[h]?.join(' · ')||'chưa có'].forEach((t,i)=>{const td=el('td',t);if(i===3&&Math.abs(w.errors[h])>=2)td.className='error-high';row.append(td);});table.append(row);}$('scores').replaceChildren(table);
 $('phoneButtons').replaceChildren();const body=$('phones').querySelector('tbody');body.replaceChildren();
 w.phones.forEach(p=>{const b=el('button',p.reference,'phone-button');b.dataset.phone=p.index;b.title='Chọn và nghe phoneme';b.addEventListener('click',()=>selectPhone(p.index,true));$('phoneButtons').append(b);
  const tr=el('tr');const listen=el('button','▶');listen.disabled=!p.timing;listen.setAttribute('aria-label','Nghe phoneme '+p.reference);listen.addEventListener('click',()=>selectPhone(p.index,true));const td=el('td');td.append(listen);tr.append(td);
  const stress=p.reference_class===null?(p.kind==='consonant'?'N/A':'Thiếu dấu'):`${p.reference_class} · ${p.stress_status}`;
  [p.reference,p.kind==='vowel'?'Nguyên âm':p.kind==='consonant'?'Phụ âm':'Unknown',stress,fmt(p.phone_accuracy_target,2),p.expert_quality?.join(' · ')||'chưa có',p.class_target?.map(v=>fmt(v,1)).join(' / ')||'chưa có',p.timing?`${fmt(p.timing.start)}–${fmt(p.timing.end)}`:'chưa có'].forEach(t=>tr.append(el('td',t)));body.append(tr);
 });
 apiRawWord(w);
 $('selectedPhone').textContent=`Reference: ${w.phones.map(p=>p.reference).join(' ')}. Nhấn một phoneme để xem ID stress, class target và nghe đoạn. ${w.expert_phone_info.valid?'Đã khớp annotation 5 chuyên gia.':'Annotation không khớp: '+w.expert_phone_info.reason}`;
 markResult();draw();
}
function apiRawWord(w){
 $('rawAnnotations').replaceChildren();
 for(let i=0;i<w.expert_phone_annotations.length;i++)$('rawAnnotations').append(el('div',`Chuyên gia ${i+1}: ${w.expert_phone_annotations[i]}`,'annotation'));
 if(w.expert_phone_info.insertions.length)$('rawAnnotations').append(el('pre',JSON.stringify({insertions:w.expert_phone_info.insertions},null,2)));
}
function selectPhone(i,play=false){const w=state.utterance.words[state.wordId],p=w.phones[i];state.phone=i;state.range=p.timing;
 document.querySelectorAll('.phone-button').forEach(n=>n.classList.toggle('selected',Number(n.dataset.phone)===i));
 $('selectedPhone').textContent=`${p.reference} → base ${p.base} · ${p.kind} · Reference stress ID ${p.reference_stress_id} · stress mask ${p.reference_stress_mask}. `+(p.reference_class===null?'Không có stress class; không tự gán 0.':`Reference class ${p.reference_class} (${p.stress_status}). `)+` Phone target ${fmt(p.phone_accuracy_target,2)}; class target [${p.class_target?.map(x=>fmt(x,1)).join(', ')||'chưa có'}]. Đây là nhãn chuyên gia, chưa phải dự đoán âm người đọc.`;
 draw();if(play&&p.timing)playRange(p.timing);
}
function playRange(range){if(!range)return;const a=$('audio');state.range=range;state.clipEnd=range.end;
 const start=()=>{a.currentTime=range.start;a.play().catch(e=>notice('Không phát được audio: '+e.message,true));};
 if(a.readyState>=1)start();else a.addEventListener('loadedmetadata',start,{once:true});draw();}
function draw(){if(!state.wave)return;const c=$('wave'),box=c.getBoundingClientRect(),dpr=window.devicePixelRatio||1;
 c.width=Math.max(1,Math.round(box.width*dpr));c.height=165*dpr;const ctx=c.getContext('2d');ctx.scale(dpr,dpr);const width=box.width,height=165,duration=state.wave.duration;
 ctx.fillStyle='#f9fbfd';ctx.fillRect(0,0,width,height);
 if(state.range){ctx.fillStyle=state.phone===null?'#ffdfaa70':'#76d4d970';ctx.fillRect(state.range.start/duration*width,10,(state.range.end-state.range.start)/duration*width,height-35);}
 ctx.strokeStyle='#157481';ctx.lineWidth=1;ctx.beginPath();state.wave.peaks.forEach(([lo,hi],i)=>{const x=i/state.wave.peaks.length*width;ctx.moveTo(x,75-hi*58);ctx.lineTo(x,75-lo*58);});ctx.stroke();
 ctx.strokeStyle='#c7d2dd';ctx.beginPath();ctx.moveTo(0,75);ctx.lineTo(width,75);ctx.stroke();
 const t=$('audio').currentTime||0;ctx.strokeStyle='#d5682c';ctx.lineWidth=2;ctx.beginPath();ctx.moveTo(t/duration*width,4);ctx.lineTo(t/duration*width,140);ctx.stroke();
 ctx.fillStyle='#667a8c';ctx.font='11px Segoe UI';for(let i=0;i<=8;i++){const x=i/8*width;ctx.textAlign=i===0?'left':i===8?'right':'center';ctx.fillText(fmt(i/8*duration,1)+'s',x,156);}
 $('time').textContent=fmt(t,2)+' / '+fmt(duration,2)+' s';
}
$('playWord').addEventListener('click',()=>{state.phone=null;playRange(state.utterance.words[state.wordId].timing);});
$('playFull').addEventListener('click',()=>{state.clipEnd=null;$('audio').currentTime=0;$('audio').play().catch(e=>notice(e.message,true));});
$('speed').addEventListener('change',()=>$('audio').playbackRate=Number($('speed').value));
$('wave').addEventListener('pointerdown',e=>{if(!state.wave)return;state.clipEnd=null;const r=$('wave').getBoundingClientRect();$('audio').currentTime=Math.max(0,Math.min(1,(e.clientX-r.left)/r.width))*state.wave.duration;draw();});
$('audio').addEventListener('timeupdate',()=>{if(state.clipEnd!==null&&$('audio').currentTime>=state.clipEnd){$('audio').pause();state.clipEnd=null;}draw();});
let animation=null;function animate(){draw();if(!$('audio').paused)animation=requestAnimationFrame(animate);}
$('audio').addEventListener('play',()=>{cancelAnimationFrame(animation);animate();});
window.addEventListener('resize',()=>{draw();drawClassChart();});
let debounce; $('search').addEventListener('input',()=>{clearTimeout(debounce);debounce=setTimeout(()=>list(),200);});
for(const id of ['task','target'])$(id).addEventListener('change',()=>{list();if(state.utterance)selectWord(state.wordId);});
$('more').addEventListener('click',()=>list(true));$('sameWord').addEventListener('click',()=>{$('search').value=state.utterance.words[state.wordId].text;list();});
async function boot(){try{state.meta=await api('/api/meta');const m=state.meta;$('runBadge').textContent=`${m.n_utterances} câu · ${m.n_words} từ · checkpoint epoch ${m.checkpoint_epoch??'chưa xác định'}`;
 notice(`Đang xem checkpoint ${m.checkpoint_epoch===null?'chưa xác định':m.checkpoint_epoch} / đã train ${m.completed_epochs??'?'} epoch. Reference và annotation là nhãn; tool không nhận dạng lại người đọc. Source: ${m.source}`);await list();renderClassMetrics();}catch(e){notice(e.message,true);}}
function classRows(){return (state.meta?.history||[]).filter(r=>Number.isFinite(r.validation?.classification?.cross_entropy));}
function renderClassMetrics(){
 const rows=classRows(),box=$('classMetrics');box.replaceChildren();$('classHistory').querySelector('tbody').replaceChildren();
 if(!rows.length){box.append(el('span','Không có Class CE trong artifact này.'));$('downloadClass').disabled=true;return;}
 const selected=rows.find(r=>r.epoch===state.meta.checkpoint_epoch),last=rows[rows.length-1],minimum=rows.reduce((a,b)=>a.validation.classification.cross_entropy<=b.validation.classification.cross_entropy?a:b);
 for(const [label,r] of [['Checkpoint',selected],['Epoch cuối',last],['CE nhỏ nhất',minimum]])box.append(el('span',r?`${label}: epoch ${r.epoch} · CE ${fmt(r.validation.classification.cross_entropy,6)}`:`${label}: chưa có`));
 for(const r of rows){const tr=el('tr');[r.epoch,fmt(r.validation.classification.cross_entropy,8),r.validation.classification.n_phones,r.epoch===state.meta.checkpoint_epoch?'Đã chọn theo Stress PCC':''].forEach(v=>tr.append(el('td',v)));$('classHistory').querySelector('tbody').append(tr);}
 drawClassChart();
}
function drawClassChart(){
 const rows=classRows(),c=$('classChart');if(!rows.length||!$('classPanel').open)return;
 const width=c.getBoundingClientRect().width;if(width<1)return;const height=180,dpr=window.devicePixelRatio||1;c.width=width*dpr;c.height=height*dpr;
 const ctx=c.getContext('2d');ctx.scale(dpr,dpr);ctx.fillStyle='#f9fbfd';ctx.fillRect(0,0,width,height);
 const values=rows.map(r=>r.validation.classification.cross_entropy),min=Math.min(...values),max=Math.max(...values),pad=Math.max((max-min)*.15,.001),lo=Math.max(0,min-pad),hi=max+pad;
 const x=e=>52+(e-rows[0].epoch)/Math.max(1,rows[rows.length-1].epoch-rows[0].epoch)*(width-74),y=v=>145-(v-lo)/(hi-lo)*126;
 ctx.font='11px Segoe UI';ctx.lineWidth=1;
 for(let i=0;i<5;i++){const v=lo+(hi-lo)*i/4;ctx.fillStyle='#64768a';ctx.fillText(fmt(v,3),4,y(v)+4);ctx.strokeStyle='#dce3ea';ctx.beginPath();ctx.moveTo(48,y(v));ctx.lineTo(width-15,y(v));ctx.stroke();}
 ctx.strokeStyle='#087f8c';ctx.lineWidth=2;ctx.beginPath();rows.forEach((r,i)=>i?ctx.lineTo(x(r.epoch),y(values[i])):ctx.moveTo(x(r.epoch),y(values[i])));ctx.stroke();
 const selected=rows.find(r=>r.epoch===state.meta.checkpoint_epoch);if(selected){ctx.strokeStyle='#d5682c';ctx.setLineDash([4,4]);ctx.beginPath();ctx.moveTo(x(selected.epoch),8);ctx.lineTo(x(selected.epoch),150);ctx.stroke();ctx.setLineDash([]);}
 ctx.fillStyle='#64768a';for(let i=0;i<6;i++){const e=rows[0].epoch+Math.round((rows[rows.length-1].epoch-rows[0].epoch)*i/5);ctx.fillText('Ep '+e,x(e)-12,170);}
}
$('classPanel').addEventListener('toggle',drawClassChart);
$('downloadClass').addEventListener('click',()=>{const rows=classRows();if(!rows.length)return;const csv=['epoch,validation_class_cross_entropy,n_phones,selected_checkpoint',...rows.map(r=>[r.epoch,r.validation.classification.cross_entropy,r.validation.classification.n_phones,r.epoch===state.meta.checkpoint_epoch].join(','))].join('\r\n');const url=URL.createObjectURL(new Blob([csv],{type:'text/csv;charset=utf-8'}));const a=el('a');a.href=url;a.download='validation_class_loss.csv';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);});
boot();
