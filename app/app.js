(()=> {
const $=id=>document.getElementById(id), K="nexus.chats.v2", S="nexus.settings.v1";
let chats=read(K,[]),active=chats[0]?.id||null,view="chat",poll=null,busy=false,currentTask="";
function read(k,d){try{return JSON.parse(localStorage.getItem(k))??d}catch{return d}}
function base(){return(read(S,{}).apiUrl||"http://127.0.0.1:8000").replace(/\/$/,"")}
function save(){localStorage.setItem(K,JSON.stringify(chats))}
function current(){return chats.find(c=>c.id===active)}
function closeSide(){$("sidebar").classList.remove("open")}
function render(){
 const nav=$("chatList");nav.replaceChildren();const q=$("searchChats").value.toLowerCase();
 chats.filter(c=>c.title.toLowerCase().includes(q)).forEach(c=>{
  const row=document.createElement("div");row.className="entry"+(c.id===active?" active":"");
  const open=document.createElement("button");open.className="entry";open.style.flex="1";
  const name=document.createElement("span");name.textContent=c.title;open.append("◷",name);
  open.onclick=()=>{active=c.id;showView("chat");render();closeSide()};
  const del=document.createElement("button");del.textContent="×";del.onclick=()=>{chats=chats.filter(x=>x.id!==c.id);if(active===c.id)active=chats[0]?.id||null;save();render()};
  row.append(open,del);nav.append(row)
 });
 const host=$("messages");host.replaceChildren();const c=current();
 $("welcome").classList.toggle("hidden",!!c?.messages.length);
 (c?.messages||[]).forEach(m=>{const row=document.createElement("div");row.className="message "+m.role;
  if(m.role==="assistant"){const av=document.createElement("div");av.className="avatar";av.textContent="N";row.append(av)}
  const b=document.createElement("div");b.className="bubble";b.textContent=m.content;row.append(b);host.append(row)
 })
}
function showView(v){
 view=v;$("conversation").classList.toggle("hidden",v!=="chat");$("learningView").classList.toggle("hidden",v!=="learning");
 $("chatFooter").classList.toggle("hidden",v!=="chat");$("chatTab").classList.toggle("selected",v==="chat");
 $("learningTab").classList.toggle("selected",v==="learning");$("headerTitle").textContent=v==="chat"?"Рабочее пространство":"Центр развития NEXUS";
 if(v==="learning"){refreshModel();refreshKnowledge();refreshTraining();refreshFineTune();refreshResources();refreshCandidates();refreshSemantic();refreshMemory();refreshAgent();refreshVision();if(!poll)poll=setInterval(()=>{refreshModel();refreshKnowledge();refreshResources();refreshFineTune();refreshSemantic()},5000)}
 else if(poll){clearInterval(poll);poll=null}
}
function append(role,content){const c=current();c.messages.push({role,content});save();render()}
function setStatus(ok,label){$("connectionLabel").textContent=label;$("apiStatus").textContent=label;$("statusDot").classList.toggle("online",ok);$("modelDot").classList.toggle("online",ok);$("modelLabel").textContent=ok?"NEXUS · API online":"NEXUS · offline"}
async function check(){
 try{const r=await fetch(base()+"/health");if(!r.ok)throw Error();const d=await r.json();const m=d.model||{};
  setStatus(true,m.ready?"Qwen3 загружена":m.state==="downloading"?"Загрузка модели…":"API доступен · модель не загружена")
 }catch{setStatus(false,"API недоступен")}
}
async function send(raw){
 const message=raw.trim();if(!message||busy)return;let c=current();
 if(!c){c={id:Date.now().toString(36),title:message.slice(0,42),messages:[]};chats.unshift(c);active=c.id}
 if(!c.messages.length)c.title=message.slice(0,42);
 $("promptInput").value="";append("user",message);busy=true;$("sendButton").disabled=true;
 const pending=document.createElement("div");pending.className="message assistant";pending.id="pending";pending.textContent="NEXUS обрабатывает запрос…";$("messages").append(pending);
 try{
  const history=c.messages.slice(0,-1).slice(-20);
  const r=await fetch(base()+"/api/chat",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({message,history,mode:"local"})});
  const d=await r.json();if(!r.ok)throw Error(d.detail||("HTTP "+r.status));
  let answer=d.answer||"Пустой ответ модели";
  if(d.plan?.length)answer+="\n\nПлан: "+d.plan.join(" → ");
  if(d.tools?.length)answer+="\nИнструменты: "+d.tools.map(t=>t.name+" ("+t.status+")").join(", ");
  if(d.sources?.length)answer+="\n\nИсточники:\n"+d.sources.map(s=>"["+s.id+"] "+s.title+" — "+s.url).join("\n");
  append("assistant",answer);
  const row=$("messages").querySelector(".message.assistant:last-child");
  if(row){const controls=document.createElement("div");controls.className="actions";
   for(const [rating,label] of [[1,"Полезно"],[-1,"Не помогло"]]){const button=document.createElement("button");button.textContent=label;button.onclick=async()=>{button.disabled=true;try{const correction=rating<0?(window.prompt("Если можешь, введи исправленный ответ. Он попадёт только в очередь на ручное одобрение:")||""):"";
    const r=await fetch(base()+"/api/feedback",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({rating,task_type:d.task_type||"general",prompt:message,answer:d.answer||"",correction})});if(!r.ok)throw Error("feedback error");button.textContent="Учтено";await refreshMemory()}catch{button.disabled=false}};controls.append(button)}
   row.append(controls)
  }
 }catch(e){append("assistant","Не удалось получить ответ: "+e.message);setStatus(false,"Проверь API и локальную модель")}
 finally{$("pending")?.remove();busy=false;$("sendButton").disabled=false}
}
async function refreshModel(){
 try{
  const r=await fetch(base()+"/api/model/status");if(!r.ok)throw Error("API error");const d=await r.json();
  const labels={not_installed:"Модель не установлена",downloading:"Загрузка модели…",loading:"Загрузка модели в память…",ready:"Qwen3 загружена и готова",downloaded:"Файл загружен, модель не запущена",error:"Ошибка установки"};
  $("modelState").textContent=labels[d.state]||d.state;$("modelDotState").classList.toggle("active",d.ready);
  $("installModel").disabled=["downloading","loading"].includes(d.state)||d.ready;
  $("installModel").textContent=d.ready?"✓ Модель готова":d.downloaded?"Запустить модель":"↓ Установить модель";
  $("modelDetail").textContent=d.error|| (d.ready?"Режим: "+d.backend+" · LoRA: "+(d.adapter_active?"активен":d.adapter_available?"сохранён — перезапусти NEXUS":"нет")+" · GPU-слоёв: "+d.gpu_layers:(d.adapter_active?"Найден адаптер: после перезапуска загрузится версия с дообученными весами.":"Загрузка около 429 МБ, затем модель запускается локально."));
 }catch(e){$("modelState").textContent="API недоступен";$("modelDetail").textContent=e.message}
}
async function installModel(){
 $("installModel").disabled=true;$("modelState").textContent="Запуск установки…";
 try{const r=await fetch(base()+"/api/model/install",{method:"POST"});const d=await r.json();if(!r.ok)throw Error(d.detail||"Не удалось начать установку");await refreshModel()}
 catch(e){$("modelState").textContent="Ошибка";$("modelDetail").textContent=e.message;$("installModel").disabled=false}
}

async function refreshResources(){
 try{
  const r=await fetch(base()+"/api/system/resources");if(!r.ok)throw Error("API error");const d=await r.json();
  $("processRam").textContent=d.process_ram_mb==null?"—":d.process_ram_mb+" MB";
  $("systemRam").textContent=d.system_ram_used_gb==null?"—":d.system_ram_used_gb+" / "+d.system_ram_total_gb+" GB";
  $("cpuUsage").textContent=d.cpu_percent==null?"—":Math.round(d.cpu_percent)+"%";
  $("gpuVram").textContent=d.gpu?Math.round(d.gpu.vram_used_mb/1024*10)/10+" / "+Math.round(d.gpu.vram_total_mb/1024*10)/10+" GB":"—";
  $("gpuUsage").textContent=d.gpu?d.gpu.name+" · "+d.gpu.utilization_percent+"%":"NVIDIA-SMI недоступен";
 }catch{$("resourceNote").textContent="Мониторинг недоступен: проверь psutil и драйвер GPU."}
}
async function refreshVision(){
 try{const r=await fetch(base()+"/api/vision/status");if(!r.ok)throw Error("API error");const d=await r.json();
  $("visionNote").textContent=d.configured?("Модель: "+d.model+" · "+(d.loaded?"загружена":"будет загружена при первом запросе")+" · CPU"):"Vision отключён. Укажи NEXUS_VISION_MODEL=Salesforce/blip-vqa-base и перезапусти NEXUS.";
 }catch(e){$("visionNote").textContent="Vision статус недоступен: "+e.message}
}
async function askVision(){
 const file=$("visionFile").files[0],question=$("visionQuestion").value.trim();if(!file||!question){$("visionNote").textContent="Выбери изображение и задай вопрос.";return}
 const form=new FormData();form.append("file",file);form.append("question",question);$("askVision").disabled=true;$("visionNote").textContent="Vision-модель анализирует изображение на CPU…";
 try{const r=await fetch(base()+"/api/vision/ask",{method:"POST",body:form});const d=await r.json();if(!r.ok)throw Error(d.detail||"Анализ не удался");$("visionNote").textContent="Ответ ("+d.model+"): "+d.answer}
 catch(e){$("visionNote").textContent="Ошибка vision: "+e.message}
 finally{$("askVision").disabled=false}
}
async function ingestDocument(){
 const file=$("documentFile").files[0];if(!file){$("documentNote").textContent="Сначала выбери файл.";return}
 const form=new FormData();form.append("file",file);$("ingestDocument").disabled=true;$("documentNote").textContent="Извлекаю текст и сохраняю в локальную базу…";
 try{const r=await fetch(base()+"/api/documents/ingest",{method:"POST",body:form});const d=await r.json();if(!r.ok)throw Error(d.detail||"Импорт не удался");
  $("documentNote").textContent="Импортирован: "+d.filename+" · символов: "+d.characters_extracted+" · новых фрагментов: "+d.chunks_added;await refreshKnowledge();
 }catch(e){$("documentNote").textContent="Ошибка импорта: "+e.message}
 finally{$("ingestDocument").disabled=false}
}
async function refreshSemantic(){
 try{const r=await fetch(base()+"/api/knowledge/semantic-status");if(!r.ok)throw Error("API error");const d=await r.json();
  $("semanticIndexed").textContent=d.indexed+" / "+d.chunks;$("semanticPending").textContent=d.pending;
  $("semanticReranker").textContent=d.reranker_enabled?"Включён":"Выключен";
  $("semanticNote").textContent=d.error||("Модель: "+d.model+". Индекс строится локально на CPU.");
 }catch(e){$("semanticNote").textContent="Семантический индекс недоступен: "+e.message}
}
async function indexSemantic(){
 $("indexSemantic").disabled=true;$("semanticNote").textContent="Загружаю embedding-модель и индексирую фрагменты. Первый запуск может занять время…";
 try{const r=await fetch(base()+"/api/knowledge/index",{method:"POST"});const d=await r.json();if(!r.ok)throw Error(d.detail||"Индексация не удалась");
  $("semanticNote").textContent="Добавлено сейчас: "+d.indexed_now+" · всего: "+d.indexed_total+" · осталось: "+d.pending;await refreshSemantic();
 }catch(e){$("semanticNote").textContent="Ошибка индексации: "+e.message}
 finally{$("indexSemantic").disabled=false}
}
async function refreshMemory(){
 try{const r=await fetch(base()+"/api/memory");if(!r.ok)throw Error("API error");const d=await r.json();const host=$("memoryList");host.replaceChildren();
  if(!d.memories.length){const p=document.createElement("p");p.textContent="Память пока пуста.";host.append(p)}
  d.memories.forEach(item=>{const line=document.createElement("div");line.className="sourceItem";
   const text=document.createElement("span");text.textContent="["+item.category+"] "+item.content;
   const remove=document.createElement("button");remove.textContent="Удалить";remove.onclick=async()=>{remove.disabled=true;try{const r=await fetch(base()+"/api/memory/"+item.id,{method:"DELETE"});if(!r.ok)throw Error("delete failed");await refreshMemory()}catch(e){$("memoryNote").textContent=e.message;remove.disabled=false}};
   line.append(text,remove);host.append(line)
  });
  $("memoryNote").textContent="Оценки ответов: "+d.feedback.positive+" положительных · "+d.feedback.negative+" отрицательных. Записи памяти добавляются только вручную.";
  const fr=await fetch(base()+"/api/feedback");if(!fr.ok)throw Error("feedback queue unavailable");const fd=await fr.json();const queue=$("feedbackCorrections");queue.replaceChildren();
  if(!fd.items.length){const p=document.createElement("p");p.textContent="Пока нет исправлений от пользователя.";queue.append(p)}
  fd.items.forEach(item=>{const card=document.createElement("div");card.className="sourceItem";
   const prompt=document.createElement("p");prompt.textContent="Запрос: "+item.prompt;
   const correction=document.createElement("p");correction.textContent="Исправление: "+item.correction;
   const approve=document.createElement("button");approve.className="primary";approve.textContent="Добавить исправление в набор обучения";
   approve.onclick=async()=>{approve.disabled=true;try{const r=await fetch(base()+"/api/feedback/"+item.id+"/approve",{method:"POST"});const result=await r.json();if(!r.ok)throw Error(result.detail||"approval failed");approve.textContent=result.dataset.added?"Добавлено":"Уже есть";}catch(e){$("memoryNote").textContent=e.message;approve.disabled=false}};
   card.append(prompt,correction,approve);queue.append(card);
  });
 }catch(e){$("memoryNote").textContent="Не удалось загрузить память: "+e.message}
}
async function saveMemory(){
 const content=$("memoryContent").value.trim(),category=$("memoryCategory").value.trim()||"general";if(!content)return;
 $("saveMemory").disabled=true;
 try{const r=await fetch(base()+"/api/memory",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({content,category})});const d=await r.json();if(!r.ok)throw Error(d.detail||"save failed");
  $("memoryContent").value="";$("memoryNote").textContent="Запись сохранена.";await refreshMemory();
 }catch(e){$("memoryNote").textContent="Ошибка: "+e.message}
 finally{$("saveMemory").disabled=false}
}
async function refreshAgent(){
 try{const r=await fetch(base()+"/api/agent/status");if(!r.ok)throw Error("API error");const d=await r.json();
  $("agentCapabilities").textContent="Планировщик: "+d.planner+" · Инструменты: "+d.available_tools.join(", ")+" · Память: "+d.memory+" · Маршруты: "+Object.keys(d.routes).join(", ");
 }catch(e){$("agentCapabilities").textContent="Возможности недоступны: "+e.message}
}
async function refreshKnowledge(){
 try{const r=await fetch(base()+"/api/knowledge/stats");if(!r.ok)throw Error();const d=await r.json();$("sourceCount").textContent=d.sources??0;$("chunkCount").textContent=d.chunks??0}
 catch{$("sourceCount").textContent="—";$("chunkCount").textContent="—"}
}
async function research(){
 const query=$("researchQuery").value.trim();if(!query)return;
 $("researchButton").disabled=true;$("researchState").textContent="Ищу материалы и сохраняю найденные страницы…";$("researchResults").replaceChildren();
 try{
  const r=await fetch(base()+"/api/research",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({query,max_results:5})});
  const d=await r.json();if(!r.ok)throw Error(d.detail||"Поиск не удался");
  $("researchState").textContent="Найдено: "+d.results_found+" · сохранено источников: "+d.sources_saved+" · добавлено фрагментов: "+d.chunks_added+" · пропущено: "+d.skipped;
  d.sources.forEach(s=>{const item=document.createElement("div");item.className="sourceItem";const a=document.createElement("a");a.href=s.url;a.target="_blank";a.rel="noopener noreferrer";a.textContent=s.title;const p=document.createElement("p");p.textContent=s.excerpt;item.append(a,p);$("researchResults").append(item)});
  await refreshKnowledge()
 }catch(e){$("researchState").textContent="Ошибка исследования: "+e.message}
 finally{$("researchButton").disabled=false}
}
async function refreshTraining(){
 try{const r=await fetch(base()+"/api/training/status");if(!r.ok)throw Error("API error");const d=await r.json();
  $("trainingState").textContent=d.running?"Обучение выполняется":d.return_code===0?"Завершено":"Ожидание / остановлено";
  $("trainingDot").classList.toggle("active",d.running);$("startTraining").disabled=d.running;$("stopTraining").disabled=!d.running;
  $("stepMetric").textContent=d.total_steps?d.step+" / "+d.total_steps:"—";$("trainMetric").textContent=d.train_loss?.toFixed(4)??"—";$("valMetric").textContent=d.validation_loss?.toFixed(4)??"—";
  $("trainingProgress").style.width=d.total_steps?Math.min(100,d.step/d.total_steps*100)+"%":"0%";$("trainingLog").textContent=d.log||"Журнал пока пуст.";
  $("qualityNote").textContent=d.log.includes("Quality gate: no improvement")?"Качество не улучшилось: прежний checkpoint сохранён.":"Это обучение не меняет веса Qwen3."
 }catch(e){$("trainingState").textContent="API недоступен";$("trainingLog").textContent=e.message}
}
async function startTraining(){
 const steps=Math.max(100,Math.min(50000,Number($("stepsInput").value)||3000)),ram_limit_gb=Number($("ramInput").value)||10;$("startTraining").disabled=true;
 try{const r=await fetch(base()+"/api/training/start",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({steps,ram_limit_gb})});const d=await r.json();if(!r.ok)throw Error(d.detail||"Не удалось запустить");await refreshTraining()}
 catch(e){$("trainingState").textContent="Ошибка запуска";$("trainingLog").textContent=e.message;$("startTraining").disabled=false}
}
async function stopTraining(){try{const r=await fetch(base()+"/api/training/stop",{method:"POST"});const d=await r.json();$("qualityNote").textContent=d.message||d.reason||"Запрос остановки отправлен";await refreshTraining()}catch(e){$("trainingLog").textContent=e.message}}


async function refreshFineTune(){
 try{
  const r=await fetch(base()+"/api/finetune/status");if(!r.ok)throw Error("API error");const d=await r.json();
  $("finetuneDatasetState").textContent="Проверенных примеров: "+d.examples+" · минимум для запуска: "+d.minimum_examples+" · адаптер: "+(d.adapter_exists?"сохранён":"ещё нет")+" · предыдущая версия: "+(d.previous_adapter_exists?"есть":"нет");
  $("finetuneState").textContent=d.running?"Дообучение выполняется":d.return_code===0?"Последний запуск завершён":d.examples<d.minimum_examples?"Нужно добавить примеры":"Готово к запуску";
  $("finetuneDot").classList.toggle("active",d.running);$("startFinetune").disabled=d.running||d.examples<d.minimum_examples;$("stopFinetune").disabled=!d.running;$("rollbackFinetune").disabled=d.running||!d.previous_adapter_exists;
  $("finetuneLog").textContent=d.log||"Журнал пока пуст.";
 }catch(e){$("finetuneState").textContent="API недоступен";$("finetuneLog").textContent=e.message}
}
async function saveFinetuneExample(){
 const prompt=$("finetunePrompt").value.trim(),answer=$("finetuneAnswer").value.trim();if(!prompt||!answer)return;
 $("saveFinetuneExample").disabled=true;
 try{
  const r=await fetch(base()+"/api/finetune/examples",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({prompt,answer})});
  const d=await r.json();if(!r.ok)throw Error(d.detail||"Не удалось сохранить пример");
  $("finetuneDatasetState").textContent=d.added?"Пример добавлен. Всего: "+d.examples:"Такой пример уже есть. Всего: "+d.examples;
  if(d.added){$("finetunePrompt").value="";$("finetuneAnswer").value=""}
  await refreshFineTune();
 }catch(e){$("finetuneState").textContent="Ошибка: "+e.message}
 finally{$("saveFinetuneExample").disabled=false}
}
async function startFineTune(){
 const steps=Math.max(10,Math.min(10000,Number($("finetuneSteps").value)||100));
 const ram_limit_gb=Math.max(4,Math.min(12,Number($("finetuneRam").value)||9));
 $("startFinetune").disabled=true;
 try{
  const r=await fetch(base()+"/api/finetune/start",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({steps,ram_limit_gb})});
  const d=await r.json();if(!r.ok)throw Error(d.detail||"Не удалось запустить дообучение");
  await refreshFineTune();
 }catch(e){$("finetuneState").textContent="Ошибка запуска";$("finetuneLog").textContent=e.message;$("startFinetune").disabled=false}
}
async function stopFineTune(){
 try{const r=await fetch(base()+"/api/finetune/stop",{method:"POST"});const d=await r.json();$("finetuneState").textContent=d.message||d.reason||"Запрос остановки отправлен";await refreshFineTune()}
 catch(e){$("finetuneLog").textContent=e.message}
}


async function refreshCandidates(){
 try{
  const r=await fetch(base()+"/api/dataset/candidates?status=pending");const d=await r.json();if(!r.ok)throw Error(d.detail||"Не удалось загрузить кандидатов");
  const s=d.stats||{};$("datasetStats").textContent="Ожидают: "+(s.pending||0)+" · одобрено: "+(s.approved||0)+" · отклонено: "+(s.rejected||0);
  const host=$("candidateList");host.replaceChildren();
  if(!d.candidates.length){const p=document.createElement("p");p.className="muted";p.textContent="Нет черновиков на проверку.";host.append(p);return}
  d.candidates.forEach(candidate=>{
   const card=document.createElement("div");card.className="sourceItem";
   const heading=document.createElement("b");heading.textContent="Кандидат #"+candidate.id;card.append(heading);
   const promptLabel=document.createElement("label");promptLabel.textContent="Вопрос";card.append(promptLabel);
   const prompt=document.createElement("textarea");prompt.rows=2;prompt.value=candidate.prompt;prompt.maxLength=8000;card.append(prompt);
   const answerLabel=document.createElement("label");answerLabel.textContent="Ответ";card.append(answerLabel);
   const answer=document.createElement("textarea");answer.rows=4;answer.value=candidate.answer;answer.maxLength=12000;card.append(answer);
   const sourceTitle=document.createElement("p");sourceTitle.textContent="Источники и подтверждающие фрагменты:";card.append(sourceTitle);
   (candidate.sources||[]).forEach(source=>{
    const a=document.createElement("a");a.href=source.url;a.target="_blank";a.rel="noopener noreferrer";a.textContent=source.title||source.url;card.append(a);
    const evidence=document.createElement("p");evidence.className="muted";evidence.textContent=source.evidence||"";card.append(evidence);
   });
   const actions=document.createElement("div");actions.className="actions";
   const edit=document.createElement("button");edit.textContent="Сохранить правки";
   edit.onclick=async()=>{edit.disabled=true;try{const r=await fetch(base()+"/api/dataset/candidates/"+candidate.id+"/edit",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({prompt:prompt.value,answer:answer.value})});const d=await r.json();if(!r.ok)throw Error(d.detail||"Ошибка");$("datasetNote").textContent="Правки сохранены для кандидата #"+candidate.id;await refreshCandidates()}catch(e){$("datasetNote").textContent=e.message}finally{edit.disabled=false}};
   const approve=document.createElement("button");approve.className="primary";approve.textContent="✓ Одобрить для обучения";
   approve.onclick=async()=>{approve.disabled=true;try{const r=await fetch(base()+"/api/dataset/candidates/"+candidate.id+"/approve",{method:"POST"});const d=await r.json();if(!r.ok)throw Error(d.detail||"Ошибка");$("datasetNote").textContent="Кандидат #"+candidate.id+" добавлен в проверенный обучающий набор.";await refreshCandidates();await refreshFineTune()}catch(e){$("datasetNote").textContent=e.message;approve.disabled=false}};
   const reject=document.createElement("button");reject.textContent="Отклонить";
   reject.onclick=async()=>{reject.disabled=true;try{const r=await fetch(base()+"/api/dataset/candidates/"+candidate.id+"/reject",{method:"POST"});const d=await r.json();if(!r.ok)throw Error(d.detail||"Ошибка");await refreshCandidates()}catch(e){$("datasetNote").textContent=e.message;reject.disabled=false}};
   actions.append(edit,approve,reject);card.append(actions);host.append(card);
  });
 }catch(e){$("datasetNote").textContent="Ошибка списка кандидатов: "+e.message}
}
async function prepareDataset(){
 const topic=$("datasetTopic").value.trim();if(!topic)return;
 $("prepareDataset").disabled=true;$("datasetNote").textContent="Модель готовит черновики по найденным материалам…";
 try{const r=await fetch(base()+"/api/dataset/prepare",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({topic,max_candidates:4})});const d=await r.json();if(!r.ok)throw Error(d.detail||"Не удалось подготовить набор");$("datasetNote").textContent="Создано черновиков: "+d.created+" · пропущено: "+d.skipped+". "+d.note;await refreshCandidates()}
 catch(e){$("datasetNote").textContent="Ошибка подготовки: "+e.message}
 finally{$("prepareDataset").disabled=false}
}


async function rollbackFineTune(){
 if(!confirm("Заменить текущий LoRA-адаптер предыдущей сохранённой версией? После этого потребуется перезапустить NEXUS."))return;
 $("rollbackFinetune").disabled=true;
 try{const r=await fetch(base()+"/api/finetune/rollback",{method:"POST"});const d=await r.json();if(!r.ok)throw Error(d.detail||"Откат не удался");$("finetuneState").textContent="Откат выполнен";$("finetuneLog").textContent=d.message||"Перезапусти NEXUS.";await refreshFineTune()}
 catch(e){$("finetuneState").textContent="Ошибка отката: "+e.message;await refreshFineTune()}
}

async function generatePractice(){
 const topic=$("practiceTopic").value.trim();if(!topic)return;
 $("generatePractice").disabled=true;$("practiceTask").textContent="Готовлю задание по материалам базы…";$("practiceFeedback").textContent="";
 try{
  const r=await fetch(base()+"/api/practice/generate",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({topic})});
  const d=await r.json();if(!r.ok)throw Error(d.detail||"Не удалось создать задание");
  currentTask=d.task;$("practiceTask").textContent=d.task;
  if(d.sources?.length)$("practiceTask").textContent+="\n\nМатериалы: "+d.sources.map(s=>s.title+" — "+s.url).join(" | ");
 }catch(e){$("practiceTask").textContent="Ошибка: "+e.message}
 finally{$("generatePractice").disabled=false}
}
async function checkPractice(){
 const answer=$("practiceAnswer").value.trim();if(!currentTask||!answer){$("practiceFeedback").textContent="Сначала создай задание и напиши ответ.";return}
 $("checkPractice").disabled=true;$("practiceFeedback").textContent="Проверяю ход решения…";
 try{
  const r=await fetch(base()+"/api/practice/check",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({task:currentTask,answer})});
  const d=await r.json();if(!r.ok)throw Error(d.detail||"Проверка не удалась");
  $("practiceFeedback").textContent=d.feedback+"\n\n"+d.note;
 }catch(e){$("practiceFeedback").textContent="Ошибка: "+e.message}
 finally{$("checkPractice").disabled=false}
}
function settings(){$("apiUrl").value=read(S,{}).apiUrl||"http://127.0.0.1:8000";$("settingsModal").classList.remove("hidden")}
$("newChat").onclick=()=>{active=null;showView("chat");render();$("promptInput").focus()};
$("searchChats").oninput=render;$("sendButton").onclick=()=>send($("promptInput").value);
$("promptInput").onkeydown=e=>{if(e.key==="Enter"&&!e.shiftKey){e.preventDefault();send(e.target.value)}};
document.querySelectorAll("[data-prompt]").forEach(b=>b.onclick=()=>{$("promptInput").value=b.dataset.prompt});
$("modeButton").onclick=()=>$("modeMenu").classList.toggle("hidden");
$("settingsButton").onclick=settings;$("closeSettings").onclick=()=>$("settingsModal").classList.add("hidden");
$("saveSettings").onclick=()=>{localStorage.setItem(S,JSON.stringify({apiUrl:$("apiUrl").value.trim()}));$("settingsModal").classList.add("hidden");check()};
$("checkApi").onclick=check;$("openSidebar").onclick=()=>$("sidebar").classList.add("open");$("closeSidebar").onclick=closeSide;
$("chatTab").onclick=()=>showView("chat");$("learningTab").onclick=()=>showView("learning");
$("askVision").onclick=askVision;$("ingestDocument").onclick=ingestDocument;$("indexSemantic").onclick=indexSemantic;$("refreshSemantic").onclick=refreshSemantic;$("saveMemory").onclick=saveMemory;$("memoryContent").onkeydown=e=>{if(e.key==="Enter")saveMemory()};
$("generatePractice").onclick=generatePractice;$("checkPractice").onclick=checkPractice;$("installModel").onclick=installModel;$("refreshModel").onclick=refreshModel;$("refreshKnowledge").onclick=refreshKnowledge;$("researchButton").onclick=research;
$("researchQuery").onkeydown=e=>{if(e.key==="Enter")research()};
$("startTraining").onclick=startTraining;$("stopTraining").onclick=stopTraining;$("refreshTraining").onclick=refreshTraining;
$("prepareDataset").onclick=prepareDataset;$("refreshCandidates").onclick=refreshCandidates;
$("saveFinetuneExample").onclick=saveFinetuneExample;$("startFinetune").onclick=startFineTune;$("stopFinetune").onclick=stopFineTune;$("rollbackFinetune").onclick=rollbackFineTune;$("refreshFinetune").onclick=refreshFineTune;
$("ramInput").oninput=()=>$("ramValue").textContent=$("ramInput").value+" ГБ";
render();check();
})();