let R, view='studio',exp='ranking',filter={},requestGeneration=0,lastInput=null,inputComparisonGeneration=0;
const $=s=>document.querySelector(s),$$=s=>[...document.querySelectorAll(s)],pct=(a,d=2)=>(100*a).toFixed(d)+'%',num=a=>Number(a).toLocaleString();
const names={};
async function api(path,options){const r=await fetch(path,options);const j=await r.json();if(!r.ok)throw Error(j.error||'请求失败');return j;}
function toast(s){$('#toast').textContent=s;$('#toast').classList.add('show');setTimeout(()=>$('#toast').classList.remove('show'),3800);}
function go(v){view=v;$$('.view').forEach(e=>e.classList.toggle('active',e.id===v));$$('nav button').forEach(e=>e.classList.toggle('active',e.dataset.view===v));$('#viewTitle').textContent=({studio:'识别工作台',overview:'实验概览',experiments:'实验分析',errors:'错误分析',theory:'算法原理',audit:'数据与复现'})[v];window.scrollTo(0,0);if(v==='errors')loadErrors();}
$$('nav button').forEach(e=>e.onclick=()=>go(e.dataset.view));$$('[data-go]').forEach(e=>e.onclick=()=>go(e.dataset.go));
function table(head,rows){return `<div class="tablewrap"><table><thead><tr>${head.map(h=>`<th>${h}</th>`).join('')}</tr></thead><tbody>${rows.map(r=>`<tr>${r.map(v=>`<td>${v}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`;}
function title(s,note=''){return `<div class="panelhead"><h2>${s}</h2><span>${note}</span></div>`;}
let chartCounter=0;
function linechart(rows,xkey,ykey,group,labels){
 const groups=[...new Set(rows.map(r=>r[group]))],xs=[...new Set(rows.map(r=>r[xkey]))],W=760,H=290,L=55,T=20,B=45,Rt=24,id='chart'+(++chartCounter);
 const values=rows.map(r=>r[ykey]),low=Math.max(0,Math.floor(Math.min(...values)*10)/10-.02),high=Math.min(1,Math.ceil(Math.max(...values)*10)/10+.02),colors=['#3565ad','#b57532','#3d8d88','#9466a5','#647a94'];
 const xx=v=>L+xs.indexOf(v)/Math.max(1,xs.length-1)*(W-L-Rt),yy=v=>T+(high-v)/(high-low||1)*(H-T-B);
 let svg=`<div class="interactivechart" id="${id}"><div class="chartscroll"><svg class="chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="可筛选实验曲线">`;
 for(let i=0;i<=4;i++){const v=low+(high-low)*i/4;svg+=`<line x1="${L}" x2="${W-Rt}" y1="${yy(v)}" y2="${yy(v)}" stroke="#e4e9f1"/><text x="${L-10}" y="${yy(v)+3}" text-anchor="end">${pct(v,0)}</text>`;}
 xs.forEach(x=>svg+=`<text x="${xx(x)}" y="${H-15}" text-anchor="middle">${labels?.[x]||x}</text>`);
 groups.forEach((g,i)=>{const rs=rows.filter(r=>r[group]===g);svg+=`<g data-series="${i}"><polyline points="${rs.map(r=>`${xx(r[xkey])},${yy(r[ykey])}`).join(' ')}" fill="none" stroke="${colors[i%5]}" stroke-width="2"/>`;rs.forEach(r=>{const note=`${names[g]||g} · ${labels?.[r[xkey]]||r[xkey]} · ${pct(r[ykey])}`;svg+=`<circle tabindex="0" cx="${xx(r[xkey])}" cy="${yy(r[ykey])}" r="4" fill="${colors[i%5]}" data-note="${note}"><title>${note}</title></circle>`;});svg+='</g>';});
 return svg+`</svg></div><div class="chartlegend">${groups.map((g,i)=>`<button data-chart="${id}" data-toggle="${i}" aria-pressed="true"><i style="background:${colors[i%5]}"></i>${names[g]||g}</button>`).join('')}</div><div class="chartfoot" aria-live="polite">点击图例显示或隐藏曲线；指向数据点查看数值。</div></div>`;
}
document.addEventListener('click',e=>{const b=e.target.closest('[data-toggle]');if(!b)return;const chart=document.getElementById(b.dataset.chart),g=chart.querySelector(`[data-series="${b.dataset.toggle}"]`);const off=b.classList.toggle('off');g.style.display=off?'none':'';b.setAttribute('aria-pressed',String(!off));});
for(const event of ['pointerover','focusin'])document.addEventListener(event,e=>{
 if(!e.target.dataset.note)return;const chart=e.target.closest('.interactivechart');
 const x=e.target.getAttribute('cx'),points=[...chart.querySelectorAll('circle')].filter(c=>c.getAttribute('cx')===x&&c.parentElement.style.display!=='none');
 chart.querySelector('.chartfoot').textContent=points.map(c=>c.dataset.note).join('  |  ');
});
function overview(){
 $('#stats').innerHTML=[['基础方法',R.method_counts.original+R.method_counts.added,'相关变体与参数配置另列'],['保存模型',R.models.length,'课程数据集与 MNIST 分开保存'],['课程数据集有标签图',num(R.audit.unique_labelled),'主测试 250 张'],['MNIST 官方测试','10,000','全量 MLP 正确 9805 张']].map(([l,v,s])=>`<div class="stat"><label>${l}</label><strong>${v}</strong><small>${s}</small></div>`).join('');
 $('#domainSummary').innerHTML=`<article class="panel">${title('主要结果','按实验条件分别列出')}${table(['实验','训练规模','测试规模','代表结果'],[['课程数据集 初始22配置','1010','250','20 个配置 100%；CART 97.60%'],['MNIST 受控比较','6000','10000','MLP 97.20%；RBF网络 96.75%；ELM 96.51%'],['MNIST 全量MLP','60000','10000','MLP 98.05%'],['课程数据集 MLP → MNIST','1010','10000','74.32%']])}<p class="prose">课程数据集的细笔画形态较集中。标准 MNIST 与双向迁移进一步检验模型对不同笔迹的适应性。</p></article>`;
}
function modelOptions(prefix='',target){if(!R)return;let keys=R.models.filter(k=>prefix?k.startsWith(prefix):!k.startsWith('mnist_'));$(target).innerHTML=keys.map(k=>`<option value="${k}" ${k===(prefix+'MLP')?'selected':''}>${(k==='mnist_full_MLP'?'MLP 全量 60000 张':names[k.replace('mnist_','')])||k}</option>`).join('');}
const canvas=$('#pad'),ctx=canvas.getContext('2d');let drawing=false,last;
function clear(){lastInput=null;inputComparisonGeneration++;if($('#inputStatus'))$('#inputStatus').textContent='等待书写';ctx.fillStyle='white';ctx.fillRect(0,0,280,280);}
clear();function point(e){const r=canvas.getBoundingClientRect();return [(e.clientX-r.left)*280/r.width,(e.clientY-r.top)*280/r.height];}
canvas.onpointerdown=e=>{lastInput=null;inputComparisonGeneration++;resetResult('输入已改变，请重新识别');drawing=true;last=point(e);canvas.setPointerCapture(e.pointerId);ctx.fillStyle='#121212';ctx.beginPath();ctx.arc(...last,$('#brush').value/2,0,Math.PI*2);ctx.fill();};
canvas.onpointermove=e=>{if(!drawing)return;const p=point(e);ctx.strokeStyle='#121212';ctx.lineWidth=$('#brush').value;ctx.lineCap='round';ctx.lineJoin='round';ctx.beginPath();ctx.moveTo(...last);ctx.lineTo(...p);ctx.stroke();last=p;};
let autoTimer;canvas.onpointerup=()=>{drawing=false;$('#inputStatus').textContent='已绘制';if($('#autoRecognize').checked){clearTimeout(autoTimer);autoTimer=setTimeout(()=>recognize({image:canvas.toDataURL('image/png')}),350);}};canvas.onpointercancel=()=>drawing=false;$('#clear').onclick=()=>{clear();resetResult('画布已清空，请重新识别');};
function showInference(j){
 if(j.model!==$('#studioModel').value)return;$('#toast').classList.remove('show');$('#inputStatus').textContent=j.input_source;const imageGeneration=requestGeneration;
 if(j.input_source!=='手写画布'){
  const im=new Image();im.onload=()=>{if(imageGeneration!==requestGeneration)return;ctx.fillStyle='white';ctx.fillRect(0,0,280,280);ctx.drawImage(im,0,0,280,280);};im.src=j.normalized;
 }
 $('#latency').textContent=j.milliseconds.toFixed(1)+' ms · 含特征提取';
 let explanation='';
 if(j.explanation?.kind==='tree'){
  explanation=`<details class="decisiondetails" open><summary>${j.explanation.title}</summary>${table(['步骤','PCA 坐标','样本取值','节点阈值','分支'],j.explanation.steps.map((s,i)=>[i+1,'PC'+s.component,s.value.toFixed(4),s.threshold.toFixed(4),s.branch]))}<p class="small">${j.explanation.note}</p></details>`;
 }
 $('#inference').innerHTML=`<div class="resulttop"><div class="resultdigit">${j.prediction}</div><div><small>规范化输入</small><br><img class="processed" src="${j.normalized}" alt="预处理图像"></div><small>${j.truth!==null?'真实标签 '+j.truth:j.input_source+' · 无真实标签'}</small></div>${j.scores.sort((a,b)=>b.normalized_score-a.normalized_score).map(s=>`<div class="scorebar ${s.label===j.prediction?'top':''}"><span>${s.label}</span><div class="scoretrack"><i style="width:${s.normalized_score*100}%"></i></div><span>${pct(s.normalized_score,1)}</span></div>`).join('')}<div class="scorenote">${j.score_note}</div>${explanation}<div class="neighborarea small">邻近训练样本 · 同一特征空间</div><div class="small">${j.neighbor_scope}</div><div class="neighborstrip">${j.neighbors.map(n=>`<label><img src="${n.image}" alt="训练样本 ${n.label}"><br>${n.label}</label>`).join('')}</div>`;
}
async function recognize(body){
 lastInput={...body};inputComparisonGeneration++;
 clearTimeout(autoTimer);const generation=++requestGeneration;$('#recognize').disabled=true;$('#latency').textContent='正在推理…';
 try{const j=await api('/api/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({model:$('#studioModel').value,...body})});if(generation===requestGeneration)showInference(j);}
 catch(e){if(generation===requestGeneration)toast(e.message);}
 finally{if(generation===requestGeneration)$('#recognize').disabled=false;}
}
$('#recognize').onclick=()=>recognize(lastInput||{image:canvas.toDataURL('image/png')});
$('#upload').onchange=async e=>{
 if(!e.target.files[0])return;clearTimeout(autoTimer);const generation=++requestGeneration;inputComparisonGeneration++;$('#recognize').disabled=true;$('#latency').textContent='正在推理…';
 let form=new FormData();form.append('image',e.target.files[0]);form.append('model',$('#studioModel').value);
 try{const image=await new Promise((resolve,reject)=>{const reader=new FileReader();reader.onload=()=>resolve(reader.result);reader.onerror=reject;reader.readAsDataURL(e.target.files[0]);});if(generation!==requestGeneration)return;lastInput={image};const j=await api('/api/predict',{method:'POST',body:form});if(generation===requestGeneration)showInference(j);}
 catch(e){if(generation===requestGeneration)toast(e.message);}
 finally{if(generation===requestGeneration)$('#recognize').disabled=false;e.target.value='';}
};
function resetResult(message='模型已切换，请重新识别'){clearTimeout(autoTimer);requestGeneration++;inputComparisonGeneration++;if($('#inputComparisonResult'))$('#inputComparisonResult').textContent='选择两个模型，比较当前输入。';$('#recognize').disabled=false;$('#latency').textContent='等待输入';$('#inference').innerHTML=`<div class="empty"><b>—</b><p>${message}</p></div>`;}
$('#studioDataset').onchange=()=>{if(!R)return;resetResult();modelOptions($('#studioDataset').value==='mnist'?'mnist_':'','#studioModel');inputComparisonOptions();loadSamples();};
let sampleGeneration=0;
async function loadSamples(){const generation=++sampleGeneration;try{const d=await api(`/api/samples?dataset=${$('#studioDataset').value}&model=${$('#studioModel').value}&limit=12&spread=1`);if(generation!==sampleGeneration)return;$('#sampleStrip').innerHTML=d.samples.map(s=>`<button class="sample" data-pos="${s.position}"><img src="${s.image}" alt="测试数字 ${s.label}"><small>真实 ${s.label} · #${s.index}</small></button>`).join('');$$('#sampleStrip button').forEach(b=>b.onclick=()=>recognize({dataset:$('#studioDataset').value,position:Number(b.dataset.pos)}));}catch(e){if(generation===sampleGeneration)toast(e.message);}}
$('#refreshSamples').onclick=loadSamples;$('#studioModel').onchange=()=>{resetResult();loadSamples();};
const comparisonPanel=document.createElement('article');comparisonPanel.className='panel';comparisonPanel.id='inputComparisonPanel';comparisonPanel.innerHTML=`${title('同一输入比较','保持图像不变，比较两个保存模型')}<div class="toolbar controls"><label class="grow">模型 A<select id="inputCompareA"></select></label><label class="grow">模型 B<select id="inputCompareB"></select></label><button class="primary" id="compareCurrentInput">比较当前输入</button></div><div id="inputComparisonResult" aria-live="polite">选择两个模型，比较当前输入。</div>`;$('#studio .studioGrid').after(comparisonPanel);
function inputComparisonOptions(){const prefix=$('#studioDataset').value==='mnist'?'mnist_':'';modelOptions(prefix,'#inputCompareA');modelOptions(prefix,'#inputCompareB');$('#inputCompareA').value=prefix+'MLP';$('#inputCompareB').value=prefix+'Ext_RBF_Network';}
$('#inputCompareA').onchange=$('#inputCompareB').onchange=()=>{inputComparisonGeneration++;$('#inputComparisonResult').textContent='模型已改变，请重新比较。';};
$('#compareCurrentInput').onclick=async()=>{const generation=++inputComparisonGeneration,button=$('#compareCurrentInput');const body=lastInput||{image:canvas.toDataURL('image/png')};const models=[$('#inputCompareA').value,$('#inputCompareB').value];button.disabled=true;$('#inputComparisonResult').textContent='正在比较…';try{const j=await api('/api/predict/compare',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({...body,models})});if(generation!==inputComparisonGeneration)return;$('#inputComparisonResult').innerHTML=`<div class="toolbar"><img class="processed" src="${j.normalized}" alt="两个模型共享的规范化输入"><span>${j.truth===null?'自由输入':'真实标签 '+j.truth}</span></div>${table(['模型','预测类别','前三候选类别','推理 ms'],j.results.map(r=>[names[r.model.replace('mnist_','')]||r.model,r.prediction,r.top_labels.join(' → '),r.milliseconds.toFixed(2)]))}<p class="small">${j.note}</p>`;}catch(e){if(generation===inputComparisonGeneration)$('#inputComparisonResult').textContent=e.message;}finally{button.disabled=false;}};
function experiments(){let html='';
 if(exp==='compare'){
  html=`<article class="panel">${title('同一测试集的模型差异','读取保存预测；不重新训练')}<div class="toolbar"><label>测试来源<select id="compareDataset"><option value="mnist">标准 MNIST · 10000 张</option><option value="teacher">课程数据集 · 250 张</option></select></label><label>模型 A<select id="compareA"></select></label><label>模型 B<select id="compareB"></select></label></div><div id="comparisonBody" aria-live="polite"></div></article>`;
 }else if(exp==='ranking'){
 html=`<article class="panel">${title('课程数据集 主实验','固定种子 20261014 · 1010 张重训练 · 250 张测试')}<div class="analysiscontrol"><input type="search" id="rankSearch" aria-label="筛选比较算法" placeholder="筛选算法名称"><select id="rankSort" aria-label="算法排序"><option value="original">按算法顺序</option><option value="accuracy">按测试准确率</option><option value="fit_seconds">按训练时间</option><option value="predict_ms_per_image">按分类时间</option></select></div><div class="toolbar"><a class="secondary" href="/api/export/benchmark.csv">导出指标 CSV</a><a class="secondary" href="/api/export/test_predictions.csv">导出逐样本预测</a></div>${table(['算法','验证准确率','测试准确率','宏 F1','Wilson 95% 区间','训练 s','分类 ms/张'],R.benchmark.map(r=>[names[r.name]||r.name,r.validation_accuracy===undefined?'成员见配置':pct(r.validation_accuracy),pct(r.accuracy),r.macro_f1.toFixed(4),r.wilson95.map(v=>pct(v)).join(' – '),r.fit_seconds?.toFixed(2)||'—',r.predict_ms_per_image?.toFixed(3)||'—']))}</article>`;
 if(R.mnist_benchmark.length)html+=`<article class="panel">${title('标准 MNIST 扩展','5000 张训练 + 1000 张验证 · 官方 10000 张测试')}${table(['算法','准确率','宏 F1','正确/总数'],[...R.mnist_benchmark,{...R.mnist_full_scale,name:'full_MLP'}].map(r=>[names[r.name]||'MLP 全量 60000 张',pct(r.accuracy),r.macro_f1.toFixed(4),`${r.correct}/${r.n}`]))}</article>`;
 if(R.stability.length)html+=`<article class="panel">${title('五次额外划分稳定性','每次重新验证选参 · 不是五个独立数据集')}${table(['算法','平均准确率','最小值','最大值'],[...new Set(R.stability.map(r=>r.name))].map(n=>{let a=R.stability.filter(r=>r.name===n).map(r=>r.accuracy);return[names[n],pct(a.reduce((a,b)=>a+b)/a.length),pct(Math.min(...a)),pct(Math.max(...a))];}))}</article>`;
 if(R.cross_domain.length)html+=`<article class="panel">${title('跨来源泛化','测试结果不用于重新选择主模型')}${table(['算法','迁移方向','准确率','宏 F1'],R.cross_domain.map(r=>[names[r.name],r.direction==='teacher_to_MNIST'?'课程数据集 → MNIST':'MNIST → 课程数据集',pct(r.accuracy),r.macro_f1.toFixed(4)]))}</article>`;
 }else if(exp==='extension'){
 const E=R.expansion;
 html=`<article class="panel">${title('新增方法的受控比较','17 种新增方法 + 2 个相关变体')}<p class="prose">沿用原固定划分和验证选参方式，原实验记录单独保留。核感知机、核 Fisher、CRC/SRC 使用有限训练字典；多项式朴素贝叶斯和 NMF 使用非负 HOG，其余方法使用训练拟合的 PCA48。下表列出有效学习样本数与实际特征。</p><div class="toolbar"><label>实验协议<select id="extensionDataset"><option value="course">课程数据集 · 1010 重训练 / 250 测试</option><option value="mnist">标准 MNIST · 6000 重训练 / 10000 测试</option><option value="group097">相似组隔离 0.97 · 1013 重训练 / 247 测试</option></select></label><a class="secondary" id="extensionExport" href="/api/export/expansion_course.csv">导出指标 CSV</a><a class="secondary" href="/api/export/expansion_plan.json">实验配置</a></div><div id="extensionTable"></div></article><article class="panel">${title('新增候选参数与验证结果','测试分数不参与选择')}<div id="extensionTuning"></div></article>`;
 if(E.cross_domain.length)html+=`<article class="panel">${title('新增方法的跨来源泛化','冻结模型；同一目标测试集')}${table(['算法','迁移方向','准确率','宏 F1'],E.cross_domain.map(r=>[names[r.name],r.direction==='course_to_mnist'?'课程数据集 → MNIST':'MNIST → 课程数据集',pct(r.accuracy),r.macro_f1.toFixed(4)]))}</article>`;
 if(E.feature_ablations.length)html+=`<article class="panel">${title('特征表示与训练规模','仅使用验证集评价')}${table(['数据集','算法','PCA 维数','验证准确率'],E.feature_ablations.map(r=>[r.dataset==='course'?'课程数据集':'MNIST',names[r.name],r.pca_dim??'不降维 HOG324',pct(r.accuracy)]))}${table(['数据集','算法','训练张数','验证准确率'],E.learning_curves.map(r=>[r.dataset==='course'?'课程数据集':'MNIST',names[r.name],r.n_train,pct(r.accuracy)]))}</article>`;
 if(E.tree_feature_study?.length)html+=`<article class="panel">${title('树提升方法的表示对照','固定主比较参数 · 仅验证集')}${table(['数据集','算法','表示','验证准确率'],E.tree_feature_study.map(r=>[r.dataset==='course'?'课程数据集':'MNIST',names[r.name],r.feature,pct(r.accuracy)]))}<p class="prose">原 HOG 对两种提升方法的影响并不相同。该对照只用于理解表示与轴向切分的关系，主测试模型和参数保持原记录。</p></article>`;
 if(E.robustness.length)html+=`<article class="panel">${title('新增方法的输入扰动','沿用原课程测试扰动定义')}${table(['算法','输入条件','准确率'],E.robustness.map(r=>[names[r.name],({clean:'干净',shift_2px:'右移2px',rotation_15deg:'旋转15°',noise_sigma_015:'噪声σ=.15',occlusion_6px:'中心遮挡6×6'})[r.condition],pct(r.accuracy)]))}</article>`;
 html+=`<article class="panel">${title('新增算法训练过程','实际保存的训练记录')}<div class="toolbar"><label>算法<select id="extensionHistory">${['Ext_Gradient_Boosting','Ext_AdaBoost_SAMME','Ext_Logistic_OVR','Ext_Passive_Aggressive','Ext_LVQ','Ext_Kernel_Perceptron'].map(n=>`<option value="${n}">${names[n]}</option>`).join('')}</select></label></div><div id="extensionHistoryChart"></div></article>`;
 }else if(exp==='features'){
 html=`<article class="panel">${title('特征消融','固定 kNN K=3 · 仅报告验证集')}${table(['图像规范化','特征','PCA 维数','验证准确率'],R.ablations.map(r=>[({raw:'直接缩放',center:'裁剪居中',deskew:'倾斜校正'})[r.mode],r.feature,r.dim,pct(r.validation_accuracy)]))}</article><article class="panel">${title('所有候选参数的验证记录','并列时固定选择首个候选')}${table(['算法','候选参数','验证准确率','模型训练 s'],R.tuning.map(r=>[names[r.name],JSON.stringify(r.params),pct(r.validation_accuracy),r.fit_seconds.toFixed(3)]))}</article>`;
 }else if(exp==='robust'){
 let labels={clean:'干净图像',shift_2px:'右移 2px',rotation_15deg:'旋转 +15°',noise_sigma_015:'噪声 σ=.15',occlusion_6px:'中心遮挡'};
 html=`<article class="panel">${title('固定输入扰动','同一批测试图片 · 不重新训练')}${linechart(R.robustness,'condition','accuracy','name',labels)}<p class="small">扰动作用于规范化后的图像，结果描述该输入扰动协议；不代表原始采集设备上的鲁棒性。</p></article><article class="panel">${title('训练平移增强','验证集探索 · 干净与平移输入')}${table(['是否增强','训练张数','验证输入','准确率'],R.augmentation.map(r=>[r.augmentation?'4 方向 ±2px':'无',r.train_size,labels[r.condition],pct(r.accuracy)]))}</article>`;
 }else if(exp==='training'){
 const c=R.mnist_paired_scale;
 html=`<article class="panel">${title('保存模型中的真实训练历史','从原始 history 提取 · 无重新训练')}<img class="researchfigure" src="/api/figure/training_history" alt="Softmax 感知机与 MLP 的真实训练历史">${table(['保存模型','轮数','首轮记录','末轮记录','记录定义'],R.training_histories.filter(r=>r.name!=='Averaged_Perceptron').map(r=>[r.name,r.epochs,r.first.toFixed(6),r.last.toFixed(6),r.definition==='online_update_count'?'在线错分更新次数':'轮末训练 CE + L2']))}<p class="prose">图中没有逐轮验证损失。不同正则、结构和训练规模下，损失绝对值不能直接用来排名泛化能力。</p></article><article class="panel">${title('训练规模扩大后哪些错误发生变化','既有 MNIST 预测的探索性配对分析')}<img class="researchfigure" src="/api/figure/mnist_paired_errors" alt="同一官方测试集的逐类错误与配对计数"><p class="prose">纠正原有错分 ${c.recovered} 张，新增错分 ${c.regressed} 张，净增 ${c.recovered-c.regressed} 张正确预测。准确率差的配对 bootstrap 95% 区间为 ${c.paired_bootstrap95.map(v=>(v*100).toFixed(2)).join(' 至 ')} 个百分点。结果描述当前测试集，未用于重新选择模型。</p></article>`;
 }else{html=`<article class="panel">${title('每类训练样本数与泛化','验证集固定 · 类内嵌套子集')}${linechart(R.learning_curves,'train_per_class','accuracy','name')}<p class="small">这是一条在课程数据集上得到的学习曲线。不能由此推导真实应用中达到同等分数所需的样本数量。</p></article>`;}
 $('#experimentContent').innerHTML=html;
 if(exp==='extension'){
  const update=()=>{const dataset=$('#extensionDataset').value,rows=R.expansion[dataset+'_benchmark']||[];
   $('#extensionExport').href='/api/export/expansion_'+dataset+'.csv';
   $('#extensionTable').innerHTML=table(['算法','特征','有效学习样本','验证准确率','测试准确率','宏 F1','训练 s','分类 ms/张'],rows.map(r=>[names[r.name],r.dim?'HOG → PCA'+r.dim:'HOG324',r.effective_training_n,pct(r.validation_accuracy),pct(r.accuracy),r.macro_f1.toFixed(4),r.fit_seconds.toFixed(3),r.predict_ms_per_image.toFixed(3)]));
   $('#extensionTuning').innerHTML=table(['算法','候选参数','验证准确率','训练 s'],(R.expansion[dataset+'_tuning']||[]).map(r=>[names[r.name],JSON.stringify(r.params),pct(r.validation_accuracy),r.wall_seconds.toFixed(3)]));
   updateExtensionHistory();
  };$('#extensionDataset').onchange=update;$('#extensionHistory').onchange=updateExtensionHistory;update();
 }
 if(exp==='compare'){
  const fill=()=>{const prefix=$('#compareDataset').value==='mnist'?'mnist_':'';modelOptions(prefix,'#compareA');modelOptions(prefix,'#compareB');$('#compareA').value=prefix+'MLP';$('#compareB').value=prefix?'mnist_full_MLP':'CART';compareModels();};
  $('#compareDataset').onchange=fill;$('#compareA').onchange=compareModels;$('#compareB').onchange=compareModels;fill();
 }
 if(exp==='ranking'){
  const body=$('#experimentContent table').querySelector('tbody'),rows=[...body.rows];
  function update(){const query=$('#rankSearch').value.toLowerCase(),key=$('#rankSort').value;const sorted=rows.filter(r=>r.cells[0].textContent.toLowerCase().includes(query));if(key!=='original'){const field={accuracy:2,fit_seconds:5,predict_ms_per_image:6}[key];sorted.sort((a,b)=>{const x=parseFloat(a.cells[field].textContent),y=parseFloat(b.cells[field].textContent);return Number.isNaN(x)?1:Number.isNaN(y)?-1:key==='accuracy'?y-x:x-y;});}body.replaceChildren(...sorted);}
  $('#rankSearch').oninput=update;$('#rankSort').onchange=update;
 }
}
let comparisonGeneration=0;
let extensionHistoryGeneration=0;
async function updateExtensionHistory(){
 const generation=++extensionHistoryGeneration,dataset=$('#extensionDataset').value,name=$('#extensionHistory').value;
 try{const d=await api('/api/expansion/history?'+new URLSearchParams({dataset,name}));if(generation!==extensionHistoryGeneration||exp!=='extension')return;
  const a=d.series,host=$('#extensionHistoryChart');if(!a.length){host.textContent=d.definition;return;}
  const W=760,H=260,L=65,T=20,B=40,min=Math.min(...a),max=Math.max(...a),low=min===max?Math.min(0,min):min,high=min===max?min+1:max,span=high-low;
  const xx=i=>L+i/Math.max(1,a.length-1)*(W-L-25),yy=v=>T+(high-v)/span*(H-T-B);
  let grid='';for(let i=0;i<=4;i++){const v=low+span*i/4;grid+=`<line x1="${L}" x2="${W-25}" y1="${yy(v)}" y2="${yy(v)}" stroke="#e4e9f1"/><text x="${L-8}" y="${yy(v)+4}" text-anchor="end">${v.toFixed(3)}</text>`;}
  host.innerHTML=`<p class="small">${d.definition} · ${a.length} 条记录；首项 ${a[0].toFixed(4)}，末项 ${a[a.length-1].toFixed(4)}</p><div class="chartscroll"><svg class="chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="${d.definition}">${grid}<polyline fill="none" stroke="#3565ad" stroke-width="2" points="${a.map((v,i)=>`${xx(i)},${yy(v)}`).join(' ')}"/>${a.map((v,i)=>`<circle cx="${xx(i)}" cy="${yy(v)}" r="2" fill="#3565ad"><title>记录 ${i+1}：${v.toFixed(6)}</title></circle>`).join('')}<text x="${L}" y="${H-12}">记录 1</text><text x="${W-25}" y="${H-12}" text-anchor="end">记录 ${a.length}</text></svg></div>`;
 }catch(e){if(exp==='extension')$('#extensionHistoryChart').textContent=e.message;}
}
async function compareModels(){
 const generation=++comparisonGeneration,host=$('#comparisonBody');host.innerHTML='<p class="prose">正在对齐测试预测…</p>';
 try{const dataset=$('#compareDataset').value,a=$('#compareA').value,b=$('#compareB').value;const d=await api('/api/compare?'+new URLSearchParams({dataset,a,b}));if(generation!==comparisonGeneration||exp!=='compare')return;
 host.innerHTML=table(['配对结果','张数','占测试集'],[['两者均正确',d.both_correct,pct(d.both_correct/d.n)],['仅 A 正确',d.a_only,pct(d.a_only/d.n)],['仅 B 正确',d.b_only,pct(d.b_only/d.n)],['两者均错误',d.both_wrong,pct(d.both_wrong/d.n)]])+`<p class="comparisonresult">预测标签不同 ${d.disagreement_count} 张；下方展示前 ${d.samples.length} 张。点击图片使用模型 B 识别。</p><div class="samplegrid">${d.samples.map(s=>`<button class="sample" data-compare-position="${s.position}"><img src="${s.image}" alt="真实 ${s.truth}，A 预测 ${s.a}，B 预测 ${s.b}"><small>真实 ${s.truth}<br>A ${s.a} · B ${s.b}</small></button>`).join('')}</div>`;
 host.querySelectorAll('[data-compare-position]').forEach(button=>button.onclick=()=>{$('#studioDataset').value=dataset;modelOptions(dataset==='mnist'?'mnist_':'','#studioModel');$('#studioModel').value=b;inputComparisonOptions();resetResult();go('studio');loadSamples();recognize({dataset,position:Number(button.dataset.comparePosition)});});
 }catch(e){if(generation===comparisonGeneration){host.textContent=e.message;toast(e.message);}}
}
const extensionTab=document.createElement('button');extensionTab.dataset.exp='extension';extensionTab.textContent='新增算法研究';$('#expTabs').append(extensionTab);
$$('#expTabs button').forEach(b=>b.onclick=()=>{exp=b.dataset.exp;$$('#expTabs button').forEach(e=>e.classList.toggle('active',e===b));experiments();});
let errorGeneration=0;
async function loadErrors(){
 const generation=++errorGeneration;
 let dataset=$('#errorDataset').value,key=$('#errorModel').value,base=key.replace('mnist_','');let rows=dataset==='mnist'?[...R.mnist_benchmark,{...R.mnist_full_scale,name:'full_MLP'},...R.expansion.mnist_benchmark]:[...R.benchmark,...R.expansion.course_benchmark],r=rows.find(r=>r.name===base);if(!r)return;
 $('#errorMetric').textContent=`准确率 ${pct(r.accuracy)} · 宏 F1 ${r.macro_f1.toFixed(4)}`;
 let matrix='<span></span>'+Array.from({length:10},(_,i)=>`<span class="label">${i}</span>`).join(''),max=Math.max(...r.confusion.flat());
 r.confusion.forEach((row,i)=>{matrix+=`<span class="label">${i}</span>`;row.forEach((n,j)=>matrix+=`<button data-t="${i}" data-p="${j}" style="background:rgba(47,98,179,${.05+.85*n/max});color:${n/max>.45?'white':'#244878'}" title="真实 ${i} → 预测 ${j}: ${n}">${n}</button>`);});$('#confusion').innerHTML=`<div class="matrix">${matrix}</div>`;
 $$('#confusion button').forEach(b=>b.onclick=()=>{filter={truth:b.dataset.t,prediction:b.dataset.p};if(b.dataset.t===b.dataset.p)$('#onlyErrors').checked=false;loadErrors();});
 $('#matrixSelection').textContent=filter.truth!==undefined?`当前筛选：真实 ${filter.truth} → 预测 ${filter.prediction}`:'未选择类别；点击单元格筛选。';$('#classMetrics').innerHTML=r.recall.map((v,i)=>`<div class="classrow"><span>${i}</span><div class="track"><i style="width:${v*100}%"></i></div><span>${pct(v,1)}</span></div>`).join('');
 try{let query=new URLSearchParams({dataset,model:key,errors:$('#onlyErrors').checked?'1':'0',limit:80,...filter});let j=await api('/api/samples?'+query);if(generation!==errorGeneration)return;$('#errorCount').textContent=`${j.total} 张满足筛选 · 最多展示 80 张`;$('#errorSamples').innerHTML=j.samples.length?j.samples.map(s=>`<button class="sample ${s.label!==s.prediction?'wrong':''}" data-pos="${s.position}"><img src="${s.image}" alt="真实 ${s.label} 预测 ${s.prediction}"><small>${s.label} → ${s.prediction} · #${s.index}</small></button>`).join(''):'<p class="prose">该筛选下没有样本。可切换算法、重置类别筛选或关闭“只看错分”。</p>';$$('#errorSamples button').forEach(b=>b.onclick=()=>{$('#studioDataset').value=dataset;modelOptions(dataset==='mnist'?'mnist_':'','#studioModel');$('#studioModel').value=key;inputComparisonOptions();resetResult();loadSamples();go('studio');recognize({dataset,position:Number(b.dataset.pos)});});}catch(e){if(generation===errorGeneration)toast(e.message);}
}
$('#errorDataset').onchange=()=>{filter={};modelOptions($('#errorDataset').value==='mnist'?'mnist_':'','#errorModel');loadErrors();};$('#errorModel').onchange=()=>{filter={};loadErrors();};$('#onlyErrors').onchange=loadErrors;$('#resetFilter').onclick=()=>{filter={};loadErrors();};
function audit(){
 let a=R.audit,s=R.similarity_audit;
 $('#auditContent').innerHTML=`<div class="auditrow"><article class="panel"><span class="pill">原始文件</span><strong>${num(a.total_files)}</strong><p>10 个类别各 126 张，另有 150 张无标签目录图片。1409 张为 250×250，1 张为 250×249。</p></article><article class="panel"><span class="pill">内容重复</span><strong>${a.unlabelled_matches} / ${a.unlabelled_files}</strong><p>无标签目录全部与类别目录逐像素重复。它不能提供独立测试证据；同类目录内没有完全重复图片。</p></article><article class="panel"><span class="pill">独立划分</span><strong>760 / 250 / 250</strong><p>训练、验证、测试内容哈希交集为零。选参后用 1010 张重训练，测试仍保持 250 张。</p></article></div><article class="panel">${title('完全重复测试的对照','这是无效评估协议示范')}<p class="prose">在全部类别图片上训练 1NN，再用重复的“数字”目录作为所谓测试集，得到 ${pct(R.leakage_demonstration.apparent_accuracy)}。主划分 1NN 也为 ${pct(R.leakage_demonstration.clean_1nn_accuracy)}，因此这次实验没有观察到准确率数值差。无效协议仍然不能评价未知样本泛化。</p></article><article class="panel">${title('规范化图像余弦相似性','阈值敏感性 · 探索性审计')}${table(['相似阈值','图边数','连通分组数','最大分组','有相似训练图的测试张数'],s.sensitivity.map(r=>[r.threshold,r.edges,r.components,r.max_component,r.test_with_similar_train]))}<p class="prose">连通分组只表示几何相似。某些分组可能含相同书写形态，链式连接也可能过度合并。资料未提供书写者身份，不能声称实现了按书写者隔离。</p></article><article class="panel">${title('相似图像按组隔离','每个组仅进入一个分区 · 单独验证选择参数')}${table(['阈值','算法','测试张数','测试准确率'],R.grouped_results.map(r=>[r.threshold,names[r.name],r.n,pct(r.accuracy)]))}</article><article class="panel">${title('复现与来源')}<p class="prose">全部模型核心计算使用 NumPy 手写实现；PIL 用于图像读写与缩放，Flask 用于本地演示，pytest 用于数学检查。标准 MNIST 从 <a href="https://github.com/cvdfoundation/mnist" target="_blank" rel="noopener">CVDF 镜像</a>获取，并与 TensorFlow Datasets 官方 SHA-256 比对。没有调用现成分类器或训练框架。</p><a class="secondary" href="/api/export/manifest.json">下载图片哈希清单</a></article>`;
}
function theory(){const q=$('#theorySearch').value.toLowerCase();$('#theoryList').innerHTML=R.catalog.filter(r=>(r.name+r.key+r.category+r.description).toLowerCase().includes(q)).map(r=>`<article class="theory"><span class="pill">${r.category}</span><h2>${r.name}</h2><div class="formula">${r.formula}</div><p>${r.description}</p>${R.theory_details[r.key]?`<details><summary>原理与实现过程</summary>${R.theory_details[r.key].map(s=>`<p>${s}</p>`).join('')}</details>`:''}</article>`).join('');}$('#theorySearch').oninput=theory;
async function init(){try{R=await api('/api/results');$('#modelCount').textContent=R.models.length+' 个';$('#connectionStatus').textContent='实验服务已连接';$('#theory .contexttag').textContent=(R.method_counts.original+R.method_counts.added)+' 种基础方法 · 变体另列';R.catalog.forEach(r=>names[r.key]=r.name);overview();modelOptions($('#studioDataset').value==='mnist'?'mnist_':'','#studioModel');modelOptions($('#errorDataset').value==='mnist'?'mnist_':'','#errorModel');inputComparisonOptions();experiments();audit();theory();loadSamples();}catch(e){toast('数据加载失败：'+e.message);}}init();
