"use strict";
const $ = (id) => document.getElementById(id);
const state = { config: null, mode: "sample", busy: false, requestVersion: 0 };
const cols = ["date", "pm25", "pm10", "no", "no2", "co", "so2", "o3"];
const limits = { pm25: 2000, pm10: 2000, no: 500, no2: 500, co: 50, so2: 500, o3: 500 };
const svgNS = "http://www.w3.org/2000/svg";
const fmt = new Intl.NumberFormat("en-IN", { maximumFractionDigits: 2 });
const status = (message, error = false) => {
  $("form-status").textContent = message;
  $("form-status").classList.toggle("error", error);
};
function emptyResult() {
  $("result").hidden = true;
  $("result-empty").hidden = false;
  $("actual-card").hidden = true;
}
function clearHistory() {
  $("history-chart").replaceChildren();
  $("history-chart").setAttribute("hidden", "");
  $("empty-history").hidden = false;
  $("history-details").hidden = true;
  $("history-body").replaceChildren();
  $("history-label").textContent = "No observations yet";
}
function svgNode(tag, attrs, text = "") {
  const node = document.createElementNS(svgNS, tag);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, String(value));
  if (text) node.textContent = text;
  return node;
}
function drawHistory(rows) {
  clearHistory();
  if (!rows.length) return;
  const ordered = [...rows].sort((a,b) => a.date.localeCompare(b.date));
  const chart = $("history-chart"), top = 18, bottom = 155, left = 55, right = 594;
  const max = Math.max(10, Math.ceil(Math.max(...ordered.map(row => row.pm25)) / 20) * 20);
  const time = (d) => Date.parse(d + "T00:00:00Z");
  const minTime = time(ordered[0].date), maxTime = time(ordered[ordered.length - 1].date);
  const x = (d) => maxTime === minTime ? (left + right) / 2 : left + (time(d) - minTime)/(maxTime - minTime)*(right-left);
  const y = (v) => bottom - v/max*(bottom-top);
  for(let i=0;i<=4;i++){
    const value=max*i/4, pos=y(value);
    chart.append(svgNode("line",{x1:left,y1:pos,x2:right,y2:pos,stroke:"#dce8e8","stroke-width":1}));
    chart.append(svgNode("text",{x:left-8,y:pos+4,fill:"#587076","font-size":11,"text-anchor":"end"},fmt.format(value)));
  }
  const points=ordered.map(row => x(row.date)+","+y(row.pm25)).join(" ");
  if(ordered.length>1)chart.append(svgNode("polyline",{points,fill:"none",stroke:"#0d8277","stroke-width":3,"stroke-linejoin":"round"}));
  ordered.forEach(row => {
    const point=svgNode("circle",{cx:x(row.date),cy:y(row.pm25),r:ordered.length>30?2.2:3.8,fill:"#0d8277"});
    point.append(svgNode("title",{},row.date+" · "+row.pm25+" µg/m³"));
    chart.append(point);
    const tr=document.createElement("tr");
    [row.date,fmt.format(row.pm25)].forEach(value=>{const td=document.createElement("td");td.textContent=value;tr.append(td)});
    $("history-body").append(tr);
  });
  chart.append(svgNode("text",{x:left,y:181,fill:"#587076","font-size":11},ordered[0].date));
  if(ordered.length>1)chart.append(svgNode("text",{x:right,y:181,fill:"#587076","font-size":11,"text-anchor":"end"},ordered[ordered.length-1].date));
  $("history-chart").removeAttribute("hidden");$("empty-history").hidden=true;$("history-details").hidden=false;
  $("history-label").textContent=ordered.length+" observed day"+(ordered.length===1?"":"s");
}
function validDate(s) {
  if (!/^\d{4}-\d{2}-\d{2}$/.test(s)) return false;
  const d=new Date(s+"T00:00:00Z");
  return !Number.isNaN(d.valueOf())&&d.toISOString().slice(0,10)===s;
}
function customPayload() {
  const city=$("city").value, date=$("forecast-date").value;
  if(!state.config.cities.includes(city))throw new Error("Choose a supported city.");
  if(!validDate(date))throw new Error("Enter a valid forecast date.");
  const text=$("history-input").value.trim();
  if(!text)throw new Error("Enter at least one dated PM2.5 observation.");
  const lines=text.split(/\r?\n/).map(l=>l.trim()).filter(Boolean);
  let header=cols;
  if(lines[0].toLowerCase().startsWith("date,")){
    header=lines.shift().split(",").map(x=>x.trim().toLowerCase());
    if(header.length!==new Set(header).size||header[0]!=="date"||!header.includes("pm25")||header.some(h=>!cols.includes(h)))throw new Error("Use only the listed CSV columns, with date and pm25 required.");
  } else {header=cols;}
  if(lines.length<1||lines.length>60)throw new Error("Enter 1–60 observation rows.");
  const dayMs=86400000, target=Date.parse(date+"T00:00:00Z"), seen=new Set();
  const rows=lines.map((line,i)=>{
    const values=line.split(",").map(x=>x.trim()),row={};
    if(values.length>header.length||values.length<2)throw new Error("Check CSV row "+(i+1)+".");
    header.forEach((key,j)=>{
      const raw=values[j]??"";
      if(key==="date"){if(!validDate(raw))throw new Error("Invalid date on row "+(i+1)+".");row.date=raw;return;}
      if(!raw&&key!=="pm25"){row[key]=null;return;}
      const value=Number(raw);
      if(!raw||!Number.isFinite(value)||value<0||value>limits[key])throw new Error("Invalid "+key+" on row "+(i+1)+".");
      row[key]=value;
    });
    if(row.pm25===undefined)throw new Error("Each row needs PM2.5.");
    const t=Date.parse(row.date+"T00:00:00Z");
    if(t>=target||target-t>60*dayMs||seen.has(row.date))throw new Error("History dates must be unique and within the 60 days before the forecast date.");
    seen.add(row.date);return row;
  });
  const yesterday=new Date(target-dayMs).toISOString().slice(0,10);
  if(!seen.has(yesterday))throw new Error("History must include the day immediately before the forecast date ("+yesterday+").");
  return {city,date,history:rows.sort((a,b)=>a.date.localeCompare(b.date))};
}
function setMode(mode) {
  if(!state.config||state.busy)return;
  state.mode=mode;state.requestVersion++;
  $("sample-mode").setAttribute("aria-pressed",String(mode==="sample"));
  $("custom-mode").setAttribute("aria-pressed",String(mode==="custom"));
  $("city").disabled=mode==="sample";$("forecast-date").disabled=mode==="sample";
  $("custom-history").hidden=mode==="sample";emptyResult();status("");
  if(mode==="sample"){
    $("city").value=state.config.sample.city;$("forecast-date").value=state.config.sample.date;
    $("mode-note").textContent="Replay a documented historical held-out example from "+state.config.sample.city+", "+state.config.sample.date+".";
    drawHistory(state.config.sample.history);
  }else{
    $("city").value="";$("forecast-date").value="";$("history-input").value="";
    $("mode-note").textContent="Enter your own dated pollution measurements. The app does not retrieve current air quality.";
    clearHistory();
  }
}
function setBusy(busy) {
  state.busy=busy;
  $("run-forecast").disabled=busy||!state.config;
  $("sample-mode").disabled=busy;$("custom-mode").disabled=busy;
  $("city").disabled=busy||state.mode==="sample";$("forecast-date").disabled=busy||state.mode==="sample";
  $("history-input").disabled=busy;$("preview-history").disabled=busy;
  $("run-forecast").textContent=busy?"Calculating…":"Run forecast →";
}
function renderEvidence(model) {
  const rf=model.comparison.find(m=>m.model==="random_forest");
  const baseline=model.comparison.find(m=>m.model==="naive_persistence");
  $("rf-rmse").textContent=rf.rmse;$("baseline-rmse").textContent=baseline.rmse;
  $("test-rows").textContent=fmt.format(model.n_test);
  $("test-dates").textContent=model.test_date_min+" to "+model.test_date_max;
  $("evidence-note").textContent="Random forest had lower holdout RMSE, while persistence had slightly lower MAE ("+baseline.mae+" vs "+rf.mae+" µg/m³). Training window: "+model.train_date_min+" to "+model.train_date_max+".";
}
function renderResult(data, mode) {
  if(!Number.isFinite(data.predicted_pm25)||!Number.isFinite(data.aqi_subindex))throw new Error("The model returned an invalid estimate.");
  $("result-location").textContent=data.city+" · "+data.date;
  $("prediction").textContent=fmt.format(data.predicted_pm25);
  $("subindex-value").textContent=fmt.format(data.aqi_subindex);
  $("category").textContent=data.aqi_category;
  $("actual-card").hidden=mode!=="sample";
  if(mode==="sample")$("actual-value").textContent=fmt.format(state.config.sample_actual_pm25)+" µg/m³";
  $("result-model").textContent="Model: "+data.model_name.replaceAll("_"," ")+" · "+data.aqi_basis;
  $("result-empty").hidden=true;$("result").hidden=false;
}
$("sample-mode").addEventListener("click",()=>setMode("sample"));
$("custom-mode").addEventListener("click",()=>setMode("custom"));
$("preview-history").addEventListener("click",()=>{
  try{drawHistory(customPayload().history);status("Observations validated. Ready to forecast.");}
  catch(err){clearHistory();status(err.message,true);}
});
["city","forecast-date","history-input"].forEach(id=>$(id).addEventListener("input",()=>{if(state.mode==="custom"){state.requestVersion++;emptyResult();clearHistory();status("");}}));
$("forecast-form").addEventListener("submit",async(event)=>{
  event.preventDefault();if(state.busy||!state.config)return;
  let payload;const mode=state.mode;
  try{payload=mode==="sample"?state.config.sample:customPayload();drawHistory(payload.history);}
  catch(err){emptyResult();clearHistory();status(err.message,true);return;}
  emptyResult();setBusy(true);status("Running the historical model…");
  const version=++state.requestVersion,controller=new AbortController(),timeout=setTimeout(()=>controller.abort(),30000);
  try{
    const response=await fetch("/predict",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(payload),signal:controller.signal});
    const data=await response.json();
    if(!response.ok)throw new Error(typeof data.detail==="string"?data.detail:"Please check the observation dates and values.");
    if(version!==state.requestVersion)return;
    renderResult(data,mode);status("Forecast calculated. See the model output.");
  }catch(err){if(version===state.requestVersion){emptyResult();status(err.name==="AbortError"?"The service took too long. Try again when it is available.":err.message||"Forecast unavailable.",true);}}
  finally{clearTimeout(timeout);setBusy(false);}
});
async function init() {
  try{
    const response=await fetch("/demo-config",{cache:"no-store"});
    if(!response.ok)throw new Error("The historical sample is unavailable. Please try again later.");
    state.config=await response.json();
    $("city").replaceChildren(new Option("Choose city",""),...state.config.cities.map(city=>new Option(city,city)));
    renderEvidence(state.config.model);setMode("sample");setBusy(false);
  }catch(err){state.config=null;status(err.message,true);$("mode-note").textContent="The demo could not load its model information.";$("evidence-note").textContent="Model metadata unavailable.";}
}
init();
