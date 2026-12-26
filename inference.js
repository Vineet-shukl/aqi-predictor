/* Pure browser inference from the public fitted sklearn random forest.
 * No network or storage access; all supplied observations stay in memory.
 */
(function (root) {
  "use strict";
  const DAY = 86400000;
  const limits = {pm25:2000,pm10:2000,no:500,no2:500,co:50,so2:500,o3:500};
  const features = ["pm25_lag_1","pm25_lag_2","pm25_lag_3","pm25_lag_7","pm25_lag_14",
    "pm25_roll_mean_7","pm25_roll_mean_14","pm25_roll_std_7","pm25_delta_1",
    "pm10_lag_1","no2_lag_1","no_lag_1","co_lag_1","so2_lag_1","o3_lag_1",
    "month","dayofweek","month_sin","month_cos"];
  const dateMs = str => {
    if(typeof str!=="string"||!/^\d{4}-\d{2}-\d{2}$/.test(str))throw Error("Invalid calendar date.");
    const ts=Date.parse(str+"T00:00:00Z");
    if(!Number.isFinite(ts)||new Date(ts).toISOString().slice(0,10)!==str)throw Error("Invalid calendar date.");
    return ts;
  };
  const average = values=>values.reduce((a,b)=>a+b,0)/values.length;
  const finite = n=>typeof n==="number"&&Number.isFinite(n);
  const round=(value,digits)=>Number(value.toFixed(digits));
  function vector(model, payload) {
    if(model.schema!==1||model.numeric_features.join("|")!==features.join("|"))throw Error("Unsupported model export.");
    if(typeof payload.city!=="string")throw Error("Choose a supported city.");
    const city=model.cities.find(c=>c.toLowerCase()===payload.city.trim().toLowerCase());
    if(!city)throw Error("Choose a supported city.");
    const target=dateMs(payload.date);
    if(!Array.isArray(payload.history)||payload.history.length<1||payload.history.length>60)throw Error("Enter 1–60 observations.");
    const rows=new Map();
    for(const row of payload.history){
      const t=dateMs(row.date);
      if(t>=target||target-t>60*DAY||rows.has(t))throw Error("History dates must be unique and within the 60 days before the forecast date.");
      for(const [name,max] of Object.entries(limits)){
        const v=row[name];
        if((name==="pm25"||v!=null)&&(!finite(v)||v<0||v>max))throw Error("Invalid "+name+" value.");
      }
      rows.set(t,row);
    }
    const lag=(n,key="pm25")=>rows.get(target-n*DAY)?.[key]??NaN;
    if(!finite(lag(1)))throw Error("History must include PM2.5 for the calendar day before the forecast date.");
    const win=n=>Array.from({length:n},(_,i)=>lag(i+1));
    const w7=win(7),w14=win(14);
    const m7=w7.every(finite)?average(w7):NaN;
    const m14=w14.every(finite)?average(w14):NaN;
    const std7=finite(m7)?Math.sqrt(w7.reduce((sum,v)=>sum+(v-m7)**2,0)/6):NaN;
    const calendar=new Date(target),month=calendar.getUTCMonth()+1,day=(calendar.getUTCDay()+6)%7;
    const nums=[lag(1),lag(2),lag(3),lag(7),lag(14),m7,m14,std7,lag(1)-lag(2),
      lag(1,"pm10"),lag(1,"no2"),lag(1,"no"),lag(1,"co"),lag(1,"so2"),lag(1,"o3"),
      month,day,Math.sin(2*Math.PI*month/12),Math.cos(2*Math.PI*month/12)];
    // sklearn tree prediction internally casts input features to float32.
    return {city,values:nums.map((n,i)=>Math.fround(finite(n)?n:model.medians[i]))
      .concat(model.cities.map(c=>c===city?1:0))};
  }
  function rawPredict(model, values){
    if(!Array.isArray(model.trees)||model.trees.length===0)throw Error("Missing model trees.");
    let total=0;
    for(const tree of model.trees){
      let i=0,node=tree[0],steps=0;
      while(Array.isArray(node)){
        if(++steps>tree.length)throw Error("Invalid tree export.");
        i=values[node[0]]<=node[1]?node[2]:node[3];
        node=tree[i];
      }
      if(!finite(node))throw Error("Invalid tree output.");
      total+=node;
    }
    return Math.max(total/model.trees.length,0);
  }
  const breaks=[[0,30,0,50],[30,60,50,100],[60,90,100,200],[90,120,200,300],[120,250,300,400],[250,380,400,500]];
  function subindex(v){
    const [lo,hi,ilo,ihi]=breaks.find(b=>v<=b[1])??breaks.at(-1);
    return (ihi-ilo)/(hi-lo)*(v-lo)+ilo;
  }
  function category(v){return v<=30?"Good":v<=60?"Satisfactory":v<=90?"Moderate":v<=120?"Poor":v<=250?"Very Poor":"Severe";}
  function predict(model,payload){
    const {city,values}=vector(model,payload),v=rawPredict(model,values);
    return {city,date:payload.date,predicted_pm25:round(v,2),aqi_subindex:round(subindex(v),1),
      aqi_category:category(v),model_name:"random_forest",aqi_basis:"CPCB PM2.5 sub-index"};
  }
  const api={predict,vector,rawPredict};
  if(typeof module!=="undefined"&&module.exports)module.exports=api;
  else root.BrowserPM25=api;
})(globalThis);
